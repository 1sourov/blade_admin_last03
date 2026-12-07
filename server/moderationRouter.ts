import { type Part, HarmBlockThreshold, HarmCategory, ThinkingLevel } from '@google/genai';
import express, { type Request, type Response } from 'express';
import { requireBladeAdmin } from './adminAuth';
import {
  ADULT_MODERATION_MODEL,
  ADULT_MODERATION_RESPONSE_SCHEMA,
  createServerGeminiClient,
} from './geminiClient';
import { assertSafeRemoteMediaUrl } from './r2Client';

const MAX_THUMBNAIL_BYTES = 10 * 1024 * 1024; // 10 MB
const MAX_INLINE_VIDEO_BYTES = 18 * 1024 * 1024; // 18 MB inline threshold
const MAX_FILES_API_VIDEO_BYTES = 140 * 1024 * 1024; // 140 MB Files API bound
const FETCH_TIMEOUT_MS = 30_000;
const GEMINI_MAX_ATTEMPTS = 3;

interface FetchedMedia {
  buffer: Buffer;
  mimeType: string;
}

function inferMimeFromUrl(rawUrl: string, kind: 'video' | 'image'): string {
  const clean = rawUrl.split('?')[0].toLowerCase();
  if (kind === 'image') {
    if (clean.endsWith('.png')) return 'image/png';
    if (clean.endsWith('.webp')) return 'image/webp';
    if (clean.endsWith('.gif')) return 'image/gif';
    if (clean.endsWith('.avif')) return 'image/avif';
    return 'image/jpeg';
  }
  if (clean.endsWith('.webm')) return 'video/webm';
  if (clean.endsWith('.mov')) return 'video/quicktime';
  if (clean.endsWith('.mkv')) return 'video/x-matroska';
  if (clean.endsWith('.3gp')) return 'video/3gpp';
  if (clean.endsWith('.ogv')) return 'video/ogg';
  return 'video/mp4';
}

async function fetchSafeRemoteMedia(
  rawUrl: string,
  kind: 'video' | 'image',
  maxBytes: number
): Promise<FetchedMedia> {
  const safeUrl = await assertSafeRemoteMediaUrl(rawUrl);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);

  let res: globalThis.Response;
  try {
    res = await fetch(safeUrl.toString(), {
      method: 'GET',
      redirect: 'follow',
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }

  if (!res.ok) {
    throw new Error(`Failed to fetch ${kind} media (${res.status} ${res.statusText}).`);
  }

  if (res.url && res.url !== safeUrl.toString()) {
    await assertSafeRemoteMediaUrl(res.url);
  }

  const declaredLength = Number(res.headers.get('content-length') ?? '0');
  if (Number.isFinite(declaredLength) && declaredLength > maxBytes) {
    throw new Error(`${kind} exceeds ${Math.round(maxBytes / (1024 * 1024))} MB server scan limit.`);
  }

  const ab = await res.arrayBuffer();
  const buffer = Buffer.from(ab);
  if (buffer.byteLength === 0) {
    throw new Error(`Fetched ${kind} file is empty.`);
  }
  if (buffer.byteLength > maxBytes) {
    throw new Error(`${kind} exceeds ${Math.round(maxBytes / (1024 * 1024))} MB server scan limit.`);
  }

  const rawType = (res.headers.get('content-type') ?? '').split(';')[0].trim().toLowerCase();
  const validPrefix = kind === 'video' ? 'video/' : 'image/';
  const mimeType = rawType.startsWith(validPrefix) ? rawType : inferMimeFromUrl(safeUrl.toString(), kind);

  return { buffer, mimeType };
}

function extractGeminiErrorStatus(err: unknown): number {
  if (err && typeof err === 'object' && 'status' in err) {
    const status = Number((err as { status?: unknown }).status);
    if (Number.isInteger(status) && status >= 400 && status <= 599) {
      return status;
    }
  }
  return 500;
}

function isRetryableGeminiError(err: unknown): boolean {
  const status = extractGeminiErrorStatus(err);
  if (status === 429 || status === 502 || status === 503 || status === 504) {
    return true;
  }
  const msg = err instanceof Error ? err.message.toLowerCase() : '';
  return (
    msg.includes('unavailable') ||
    msg.includes('high demand') ||
    msg.includes('resource_exhausted') ||
    msg.includes('econnreset') ||
    msg.includes('etimedout')
  );
}

function stripJsonMarkdownFences(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.startsWith('```')) {
    return trimmed.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/i, '').trim();
  }
  return trimmed;
}

export function createModerationRouter(): express.Router {
  const router = express.Router();
  router.use(express.json({ limit: '1mb' }));
  router.use((req, res, next) => {
    requireBladeAdmin(req, res, next).catch((err) => {
      if (!res.headersSent) {
        res.status(401).json({
          error: err instanceof Error ? err.message : 'Administrator verification failed.',
        });
      }
    });
  });

  router.get('/status', (_req: Request, res: Response) => {
    const configured = Boolean((process.env.GEMINI_API_KEY ?? '').trim());
    res.json({
      configured,
      model: ADULT_MODERATION_MODEL,
      autoDeleteEnabled: false,
    });
  });

  router.post('/scan-video', async (req: Request, res: Response) => {
    const body = (req.body ?? {}) as {
      videoId?: unknown;
      videoUrl?: unknown;
      thumbnailUrl?: unknown;
      caption?: unknown;
      description?: unknown;
      hashtags?: unknown;
      category?: unknown;
    };

    const videoId = typeof body.videoId === 'string' ? body.videoId.trim() : '';
    const videoUrl = typeof body.videoUrl === 'string' ? body.videoUrl.trim() : '';
    const thumbnailUrl = typeof body.thumbnailUrl === 'string' ? body.thumbnailUrl.trim() : '';
    const caption = typeof body.caption === 'string' ? body.caption.trim().slice(0, 500) : '';
    const description =
      typeof body.description === 'string' ? body.description.trim().slice(0, 1000) : '';
    const category = typeof body.category === 'string' ? body.category.trim().slice(0, 120) : '';
    const hashtags = Array.isArray(body.hashtags)
      ? body.hashtags
          .filter((h): h is string => typeof h === 'string')
          .map((h) => h.trim())
          .filter(Boolean)
          .slice(0, 25)
      : [];

    if (!videoId) {
      res.status(400).json({ error: 'videoId is required for adult content scanning.' });
      return;
    }

    if (!videoUrl && !thumbnailUrl && !caption && !description) {
      res.status(400).json({
        error: 'At least a video URL, thumbnail URL, or text metadata is required to scan a video.',
      });
      return;
    }

    let ai;
    try {
      ai = createServerGeminiClient();
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Gemini API client initialization failed.',
      });
      return;
    }

    const parts: Part[] = [];
    const mediaInspected: string[] = [];
    let uploadedGeminiFileName: string | null = null;
    let clientClosed = false;
    req.on('close', () => {
      clientClosed = true;
    });

    try {
      if (thumbnailUrl) {
        try {
          const thumb = await fetchSafeRemoteMedia(thumbnailUrl, 'image', MAX_THUMBNAIL_BYTES);
          parts.push({
            inlineData: {
              mimeType: thumb.mimeType,
              data: thumb.buffer.toString('base64'),
            },
          });
          mediaInspected.push('thumbnail');
        } catch {
          // Continue to video stream / metadata if thumbnail fetch fails
        }
      }

      if (videoUrl) {
        try {
          const videoMedia = await fetchSafeRemoteMedia(
            videoUrl,
            'video',
            MAX_FILES_API_VIDEO_BYTES
          );
          if (videoMedia.buffer.byteLength <= MAX_INLINE_VIDEO_BYTES) {
            parts.push({
              inlineData: {
                mimeType: videoMedia.mimeType,
                data: videoMedia.buffer.toString('base64'),
              },
            });
            mediaInspected.push('video-inline');
          } else {
            const uploaded = await ai.files.upload({
              file: new globalThis.Blob([new Uint8Array(videoMedia.buffer)], {
                type: videoMedia.mimeType,
              }),
              config: {
                mimeType: videoMedia.mimeType,
                displayName: `blade-mod-${videoId}`,
              },
            });
            uploadedGeminiFileName = uploaded.name ?? null;
            let fileState = uploaded.state;
            let fileUri = uploaded.uri;
            let attempts = 0;
            while (fileState === 'PROCESSING' && uploadedGeminiFileName && attempts < 18 && !clientClosed) {
              await new Promise((r) => setTimeout(r, 1500));
              const checked = await ai.files.get({ name: uploadedGeminiFileName });
              fileState = checked.state;
              fileUri = checked.uri;
              attempts += 1;
            }
            if (fileState === 'ACTIVE' && fileUri) {
              parts.push({
                fileData: {
                  mimeType: videoMedia.mimeType,
                  fileUri,
                },
              });
              mediaInspected.push('video-file-api');
            }
          }
        } catch (vidErr) {
          if (!mediaInspected.includes('thumbnail')) {
            const msg = vidErr instanceof Error ? vidErr.message : 'Unable to fetch video media.';
            if (msg.includes('blocked') || msg.includes('Invalid') || msg.includes('HTTPS')) {
              res.status(400).json({ error: msg });
              return;
            }
          }
        }
      }

      if (mediaInspected.length === 0 && !caption && !description && hashtags.length === 0) {
        res.status(422).json({
          error: 'Could not download video or thumbnail media from storage URL and no text metadata exists.',
        });
        return;
      }

      parts.push({
        text: [
          'Evaluate this uploaded short-video submission strictly for pornographic, sexually explicit, or prohibited adult sexual content.',
          `Video ID: ${videoId}`,
          caption ? `Caption: ${caption}` : '',
          description ? `Description: ${description}` : '',
          category ? `Category: ${category}` : '',
          hashtags.length > 0 ? `Hashtags: ${hashtags.join(' ')}` : '',
          `Media streams attached: ${mediaInspected.length > 0 ? mediaInspected.join(', ') : 'metadata only'}`,
        ]
          .filter(Boolean)
          .join('\n'),
      });

      let response: Awaited<ReturnType<typeof ai.models.generateContent>> | null = null;
      let lastGeminiErr: unknown = null;

      for (let attempt = 1; attempt <= GEMINI_MAX_ATTEMPTS; attempt += 1) {
        if (clientClosed) return;
        try {
          response = await ai.models.generateContent({
            model: ADULT_MODERATION_MODEL,
            contents: {
              role: 'user',
              parts,
            },
            config: {
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              systemInstruction: [
                'You are a strict Trust & Safety video moderation classifier for the BLADE video platform.',
                'Your task is to detect pornographic, sexually explicit, or prohibited adult sexual content across the attached video frames, thumbnail image, and metadata (caption, description, hashtags).',
                'Flag (flagged=true) if ANY of the following appear:',
                '1. Pornography, explicit sexual acts, intercourse, oral/manual sex acts, or masturbation.',
                '2. Exposed human genitalia, explicit nudity, or sexually explicit close-ups.',
                '3. Graphic erotic/fetish content, sexual solicitation, adult webcam/porn promotion, or explicit pornographic captions/hashtags.',
                'Do NOT flag (flagged=false) ordinary non-pornographic videos such as sports, dance, fitness, swimwear at a beach, music clips, gaming, cooking, or educational content without nudity or sexual acts.',
                'Return strict JSON adhering to the schema. Never recommend deletion; only classify.',
              ].join(' '),
              responseMimeType: 'application/json',
              responseSchema: ADULT_MODERATION_RESPONSE_SCHEMA,
              safetySettings: [
                {
                  category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                  threshold: HarmBlockThreshold.BLOCK_ONLY_HIGH,
                },
              ],
            },
          });
          lastGeminiErr = null;
          break;
        } catch (geminiErr) {
          lastGeminiErr = geminiErr;
          if (attempt < GEMINI_MAX_ATTEMPTS && isRetryableGeminiError(geminiErr) && !clientClosed) {
            await new Promise((r) => setTimeout(r, 900 * attempt));
            continue;
          }
          throw geminiErr;
        }
      }

      if (!response) {
        throw lastGeminiErr ?? new Error('Gemini moderation classifier failed to respond.');
      }

      const candidate = response.candidates?.[0];
      const blockReason = response.promptFeedback?.blockReason;
      const finishReason = candidate?.finishReason;

      if (
        blockReason === 'PROHIBITED_CONTENT' ||
        blockReason === 'SAFETY' ||
        finishReason === 'SAFETY' ||
        finishReason === 'PROHIBITED_CONTENT'
      ) {
        res.json({
          videoId,
          flagged: true,
          category: 'pornography',
          severity: 'critical',
          confidence: 98,
          reason:
            'Flagged automatically by Gemini safety detector due to explicit sexual or prohibited adult content.',
          scannedAt: new Date().toISOString(),
          mediaInspected,
        });
        return;
      }

      const rawText = stripJsonMarkdownFences(response.text ?? '');
      if (!rawText) {
        res.status(502).json({ error: 'Gemini moderation classifier returned an empty response.' });
        return;
      }

      let parsed: {
        flagged?: boolean;
        category?: string;
        severity?: string;
        confidence?: number;
        reason?: string;
      };
      try {
        parsed = JSON.parse(rawText) as typeof parsed;
      } catch {
        res.status(502).json({ error: 'Gemini moderation classifier returned malformed JSON.' });
        return;
      }

      const confidenceNum = Number(parsed.confidence ?? 0);
      const normalizedConfidence = Number.isFinite(confidenceNum)
        ? Math.max(0, Math.min(100, Math.round(confidenceNum)))
        : 0;

      res.json({
        videoId,
        flagged: Boolean(parsed.flagged),
        category: String(parsed.category || (parsed.flagged ? 'pornography' : 'none')).trim(),
        severity: String(parsed.severity || (parsed.flagged ? 'high' : 'none')).trim(),
        confidence: normalizedConfidence,
        reason: String(parsed.reason || '').trim().slice(0, 300),
        scannedAt: new Date().toISOString(),
        mediaInspected,
      });
    } catch (err) {
      if (!res.headersSent) {
        const status = extractGeminiErrorStatus(err);
        res.status(status).json({
          error: err instanceof Error ? err.message : 'Adult content scan failed.',
        });
      }
    } finally {
      if (uploadedGeminiFileName) {
        await ai.files.delete({ name: uploadedGeminiFileName }).catch(() => undefined);
      }
    }
  });

  return router;
}
