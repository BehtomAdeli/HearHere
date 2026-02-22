/**
 * Backend API for Live Speech Bubbles
 * - POST /api/detect-language  { text } -> { language, name? }
 * - POST /api/translate        { text, targetLang, sourceLang? } -> { translatedText }
 * - POST /api/transcribe        multipart audio file -> { transcript, language, englishTranscript?, languageName }
 * Uses OpenAI (Whisper + Chat) when OPENAI_API_KEY is set.
 */

import 'dotenv/config';
import { Readable } from 'stream';
import os from 'os';
import path from 'path';
import { promises as fs } from 'fs';
import { spawn } from 'child_process';
import express from 'express';
import cors from 'cors';
import multer from 'multer';
import OpenAI, { toFile } from 'openai';

const app = express();
app.use(cors());
app.use(express.json());

const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 50 * 1024 * 1024 } });

const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const openai = OPENAI_API_KEY ? new OpenAI({ apiKey: OPENAI_API_KEY }) : null;
const HF_TOKEN = process.env.HF_TOKEN;
const HF_DIARIZATION_URL =
  process.env.HF_DIARIZATION_URL ||
  'https://api-inference.huggingface.co/models/pyannote/speaker-diarization-3.1';
const HF_DIARIZATION_FALLBACK_URL =
  process.env.HF_DIARIZATION_FALLBACK_URL ||
  'https://api-inference.huggingface.co/models/hicustomer/pyannote-speaker-diarization';
const PYANNOTE_LOCAL = String(process.env.PYANNOTE_LOCAL || '').toLowerCase() === '1';
const PYTHON_BIN = process.env.PYTHON_BIN || 'python';
const PYANNOTE_NUM_SPEAKERS = Number(process.env.PYANNOTE_NUM_SPEAKERS || 2);
const OPENAI_RETRY_COUNT = Number(process.env.OPENAI_RETRY_COUNT || 3);
const OPENAI_RETRY_BASE_MS = Number(process.env.OPENAI_RETRY_BASE_MS || 700);
const TALKNET_LOCAL = String(process.env.TALKNET_LOCAL || '').toLowerCase() === '1';
const TALKNET_REPO_PATH = process.env.TALKNET_REPO_PATH || path.join(process.cwd(), 'TalkNet-ASD');
const TALKNET_PYTHON_BIN = process.env.TALKNET_PYTHON_BIN || 'python';
const TALKNET_TIMEOUT_MS = Number(process.env.TALKNET_TIMEOUT_MS || 180000);

const PORT = process.env.PORT || 3001;

// Language names for display
const LANGUAGE_NAMES = {
  en: 'English', es: 'Spanish', fr: 'French', de: 'German', it: 'Italian',
  pt: 'Portuguese', ru: 'Russian', zh: 'Chinese', ja: 'Japanese', ko: 'Korean',
  ar: 'Arabic', hi: 'Hindi', nl: 'Dutch', pl: 'Polish', tr: 'Turkish',
};

function isRetryableNetworkError(err) {
  const code = String(err?.code || err?.cause?.code || '').toUpperCase();
  const msg = String(err?.message || '').toLowerCase();
  return (
    code === 'ECONNRESET' ||
    code === 'ETIMEDOUT' ||
    code === 'ECONNREFUSED' ||
    msg.includes('connection error') ||
    msg.includes('socket hang up')
  );
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function withRetries(fn, options = {}) {
  const retries = Math.max(1, Number(options.retries || OPENAI_RETRY_COUNT));
  const baseMs = Math.max(50, Number(options.baseMs || OPENAI_RETRY_BASE_MS));
  let lastErr = null;
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const retryable = isRetryableNetworkError(err);
      if (!retryable || attempt >= retries) break;
      const delay = baseMs * Math.pow(2, attempt - 1);
      console.warn(`retrying openai call (${attempt}/${retries - 1}) after ${delay}ms:`, err?.cause?.code || err?.code || err?.message);
      await sleep(delay);
    }
  }
  throw lastErr;
}

async function detectWithAI(text) {
  if (!openai || !text || text.length < 3) return null;
  const res = await openai.chat.completions.create({
    model: 'gpt-4o-mini',
    messages: [
      {
        role: 'system',
        content: 'Reply with only the ISO 639-1 two-letter language code (e.g. en, es, fr) for the given text. One word only.',
      },
      { role: 'user', content: text.slice(0, 500) },
    ],
    max_tokens: 10,
  });
  const code = (res.choices[0]?.message?.content || '').trim().toLowerCase().slice(0, 2);
  return code in LANGUAGE_NAMES ? code : 'en';
}

async function translateWithAI(text, targetLang, sourceLang) {
  if (!openai || !text || !targetLang) return null;
  const targetName = LANGUAGE_NAMES[targetLang] || targetLang;
  const sourceName = sourceLang && LANGUAGE_NAMES[sourceLang] ? LANGUAGE_NAMES[sourceLang] : null;
  const prompt = sourceName
    ? `Translate the following from ${sourceName} to ${targetName}. Reply with only the translation, no quotes or explanation.\n\n${text}`
    : `Translate the following to ${targetName}. Reply with only the translation, no quotes or explanation.\n\n${text}`;
  const res = await openai.chat.completions.create({
    model: 'gpt-4o-mini',
    messages: [{ role: 'user', content: prompt.slice(0, 4000) }],
    max_tokens: 1000,
  });
  return (res.choices[0]?.message?.content || '').trim();
}

async function translateSentenceBySentenceToEnglish(text, sourceLang) {
  if (!openai || !text) return null;
  const sourceName = sourceLang && LANGUAGE_NAMES[sourceLang] ? LANGUAGE_NAMES[sourceLang] : (sourceLang || 'the source language');
  const res = await openai.chat.completions.create({
    model: 'gpt-4o-mini',
    messages: [
      {
        role: 'system',
        content:
          'Translate to English sentence-by-sentence. Keep the same sentence order. ' +
          'Output plain text only, one translated sentence per line. No bullets, no numbering, no explanations.',
      },
      {
        role: 'user',
        content: `Source language: ${sourceName}\n\nText:\n${text.slice(0, 4000)}`,
      },
    ],
    max_tokens: 1200,
  });
  return (res.choices[0]?.message?.content || '').trim();
}

async function summarizeEnglishOneSentence(text) {
  if (!openai || !text) return null;
  const res = await openai.chat.completions.create({
    model: 'gpt-4o-mini',
    messages: [
      {
        role: 'system',
        content:
          'Summarize the user speech into exactly one concise English sentence that captures only the gist. ' +
          'No quotes, no preface, no extra explanation.',
      },
      {
        role: 'user',
        content: text.slice(0, 4000),
      },
    ],
    max_tokens: 80,
  });
  return (res.choices[0]?.message?.content || '').trim();
}

function parseDiarizationResponse(payload) {
  if (!payload) return [];
  // Accept several common response shapes from hosted diarization endpoints.
  const candidates = Array.isArray(payload)
    ? payload
    : (payload.segments || payload.diarization || payload.output || payload.results || []);
  if (!Array.isArray(candidates)) return [];
  const normalized = [];
  for (const item of candidates) {
    const speaker = String(item.speaker || item.label || item.spk || item.id || '').trim();
    const start = Number(item.start ?? item.start_sec ?? item.segment_start ?? 0);
    const end = Number(item.end ?? item.end_sec ?? item.segment_end ?? start);
    if (!speaker) continue;
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
    if (end <= start) continue;
    normalized.push({ speaker, start, end });
  }
  return normalized;
}

async function diarizeWithHFAt(url, buffer, contentType) {
  if (!HF_TOKEN) return null;
  const response = await fetch(url, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${HF_TOKEN}`,
      'Content-Type': contentType || 'audio/webm',
      Accept: 'application/json',
    },
    body: buffer,
  });
  const text = await response.text();
  let payload = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch (_) {
    payload = null;
  }
  if (!response.ok) {
    const msg = payload && payload.error ? payload.error : (text || `HTTP ${response.status}`);
    throw new Error(`HF diarization failed: ${msg}`);
  }
  const segments = parseDiarizationResponse(payload);
  if (segments.length === 0) return { segments: [], dominantSpeaker: '', speakerCount: 0 };

  const totals = new Map();
  for (const seg of segments) {
    const dur = Math.max(0, seg.end - seg.start);
    totals.set(seg.speaker, (totals.get(seg.speaker) || 0) + dur);
  }
  let dominantSpeaker = '';
  let dominantDuration = -1;
  for (const [speaker, duration] of totals.entries()) {
    if (duration > dominantDuration) {
      dominantDuration = duration;
      dominantSpeaker = speaker;
    }
  }
  return {
    segments,
    dominantSpeaker,
    speakerCount: totals.size,
  };
}

async function diarizeWithHF(buffer, contentType) {
  const urls = [HF_DIARIZATION_URL];
  if (
    HF_DIARIZATION_FALLBACK_URL &&
    HF_DIARIZATION_FALLBACK_URL !== HF_DIARIZATION_URL
  ) {
    urls.push(HF_DIARIZATION_FALLBACK_URL);
  }
  let lastErr = null;
  for (const url of urls) {
    try {
      const result = await diarizeWithHFAt(url, buffer, contentType);
      if (result) return { ...result, source: url };
    } catch (err) {
      lastErr = err;
    }
  }
  if (lastErr) throw lastErr;
  return null;
}

function summarizeSegments(segments) {
  if (!segments || segments.length === 0) {
    return { segments: [], dominantSpeaker: '', speakerCount: 0 };
  }
  const totals = new Map();
  for (const seg of segments) {
    const dur = Math.max(0, Number(seg.end || 0) - Number(seg.start || 0));
    const spk = String(seg.speaker || '').trim();
    if (!spk) continue;
    totals.set(spk, (totals.get(spk) || 0) + dur);
  }
  let dominantSpeaker = '';
  let bestDur = -1;
  for (const [speaker, dur] of totals.entries()) {
    if (dur > bestDur) {
      bestDur = dur;
      dominantSpeaker = speaker;
    }
  }
  return { segments, dominantSpeaker, speakerCount: totals.size };
}

async function diarizeWithLocalPyannote(buffer, ext) {
  if (!HF_TOKEN) return null;
  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'npc-pyannote-'));
  const inputPath = path.join(tempDir, `chunk.${ext || 'webm'}`);
  const scriptPath = path.join(process.cwd(), 'pyannote_local.py');
  try {
    await fs.writeFile(inputPath, buffer);
    const args = [
      scriptPath,
      '--input', inputPath,
      '--token', HF_TOKEN,
      '--num-speakers', String(PYANNOTE_NUM_SPEAKERS),
    ];
    const out = await new Promise((resolve, reject) => {
      const child = spawn(PYTHON_BIN, args, { cwd: process.cwd() });
      let stdout = '';
      let stderr = '';
      child.stdout.on('data', (d) => { stdout += String(d || ''); });
      child.stderr.on('data', (d) => { stderr += String(d || ''); });
      child.on('error', reject);
      child.on('close', (code) => {
        if (code === 0) resolve({ stdout, stderr });
        else reject(new Error(`local pyannote failed (${code}): ${stderr || stdout}`));
      });
    });
    const payload = JSON.parse((out.stdout || '').trim() || '{}');
    const normalized = parseDiarizationResponse(payload);
    const summary = summarizeSegments(normalized);
    return { ...summary, source: 'local-pyannote' };
  } finally {
    try { await fs.rm(tempDir, { recursive: true, force: true }); } catch (_) {}
  }
}

async function runTalkNetASD(buffer, ext) {
  if (!TALKNET_LOCAL) return null;
  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'npc-talknet-'));
  const inputPath = path.join(tempDir, `clip.${ext || 'webm'}`);
  const bridgePath = path.join(process.cwd(), 'talknet_bridge.py');
  try {
    await fs.writeFile(inputPath, buffer);
    const args = [
      bridgePath,
      '--repo', TALKNET_REPO_PATH,
      '--input', inputPath,
    ];
    const out = await new Promise((resolve, reject) => {
      const child = spawn(TALKNET_PYTHON_BIN, args, { cwd: process.cwd() });
      let stdout = '';
      let stderr = '';
      let done = false;
      const timer = setTimeout(() => {
        if (done) return;
        done = true;
        try { child.kill('SIGTERM'); } catch (_) {}
        reject(new Error(`talknet timed out after ${TALKNET_TIMEOUT_MS}ms`));
      }, TALKNET_TIMEOUT_MS);
      child.stdout.on('data', (d) => { stdout += String(d || ''); });
      child.stderr.on('data', (d) => { stderr += String(d || ''); });
      child.on('error', (err) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        reject(err);
      });
      child.on('close', (code) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        if (code === 0) resolve({ stdout, stderr });
        else reject(new Error(`talknet bridge failed (${code}): ${stderr || stdout}`));
      });
    });
    const payload = JSON.parse((out.stdout || '').trim() || '{}');
    return payload && typeof payload === 'object' ? payload : null;
  } finally {
    try { await fs.rm(tempDir, { recursive: true, force: true }); } catch (_) {}
  }
}

app.post('/api/detect-language', async (req, res) => {
  try {
    const { text } = req.body || {};
    if (!text || typeof text !== 'string') {
      return res.status(400).json({ error: 'Missing or invalid "text"' });
    }
    if (!openai) {
      return res.json({ language: 'en', name: 'English', mock: true });
    }
    const language = (await detectWithAI(text)) || 'en';
    res.json({
      language: language || 'en',
      name: LANGUAGE_NAMES[language] || language,
    });
  } catch (e) {
    console.error('detect-language', e);
    res.status(500).json({ error: e.message || 'Detection failed' });
  }
});

app.post('/api/translate', async (req, res) => {
  try {
    const { text, targetLang, sourceLang } = req.body || {};
    if (!text || typeof text !== 'string') {
      return res.status(400).json({ error: 'Missing or invalid "text"' });
    }
    if (!targetLang) {
      return res.status(400).json({ error: 'Missing "targetLang"' });
    }
    if (!openai) {
      return res.status(503).json({
        error: 'Translation requires OPENAI_API_KEY. Set it in the server environment.',
      });
    }
    const translatedText = await translateWithAI(text, targetLang, sourceLang);
    if (!translatedText) {
      return res.status(500).json({ error: 'Translation failed' });
    }
    res.json({ translatedText });
  } catch (e) {
    console.error('translate', e);
    res.status(500).json({ error: e.message || 'Translation failed' });
  }
});

app.post('/api/transcribe', upload.single('audio'), async (req, res) => {
  try {
    if (!req.file || !req.file.buffer || req.file.buffer.length === 0) {
      return res.status(400).json({ error: 'Missing or empty audio file. Send as multipart field "audio".' });
    }
    if (!openai) {
      return res.status(503).json({
        error: 'Transcription requires OPENAI_API_KEY. Set it in the server environment.',
      });
    }
    const ext = (req.file.originalname && req.file.originalname.split('.').pop()) || 'webm';
    const file = await toFile(req.file.buffer, `audio.${ext}`);

    const transcription = await withRetries(() =>
      openai.audio.transcriptions.create({
        file,
        model: 'whisper-1',
        response_format: 'verbose_json',
      })
    );
    const text = (transcription.text || '').trim();
    if (!text) {
      return res.json({ transcript: '', language: 'en', languageName: 'English' });
    }

    const language = await detectWithAI(text);
    const langName = LANGUAGE_NAMES[language] || language || 'English';
    let diarization = null;
    if (HF_TOKEN) {
      try {
        const ext = (req.file.originalname && req.file.originalname.split('.').pop()) || 'webm';
        diarization = PYANNOTE_LOCAL
          ? await diarizeWithLocalPyannote(req.file.buffer, ext)
          : await diarizeWithHF(req.file.buffer, req.file.mimetype || 'audio/webm');
      } catch (err) {
        console.warn('diarization', err.message || err);
      }
    }
    let englishTranscript = null;
    let assistantText = null;
    let assistantMode = null;
    if (language && language !== 'en') {
      englishTranscript = await translateSentenceBySentenceToEnglish(text, language);
      assistantText = englishTranscript || text;
      assistantMode = 'translation';
    } else {
      assistantText = await summarizeEnglishOneSentence(text);
      assistantMode = 'summary';
    }

    res.json({
      transcript: text,
      language: language || 'en',
      languageName: langName,
      englishTranscript: englishTranscript === null ? undefined : (englishTranscript || text),
      assistantText: assistantText || undefined,
      assistantMode: assistantMode || undefined,
      diarization: diarization || undefined,
    });
  } catch (e) {
    console.error('transcribe', e);
    res.status(500).json({ error: e.message || 'Transcription failed' });
  }
});

app.post('/api/asd', upload.single('video'), async (req, res) => {
  try {
    if (!req.file || !req.file.buffer || req.file.buffer.length === 0) {
      return res.status(400).json({ error: 'Missing or empty video file. Send as multipart field "video".' });
    }
    if (!TALKNET_LOCAL) {
      return res.status(503).json({ error: 'TalkNet is not enabled. Set TALKNET_LOCAL=1.' });
    }
    const ext = (req.file.originalname && req.file.originalname.split('.').pop()) || 'webm';
    const result = await runTalkNetASD(req.file.buffer, ext);
    res.json({ ok: true, talknet: result || undefined });
  } catch (e) {
    console.error('asd', e);
    res.status(500).json({ error: e.message || 'ASD failed' });
  }
});

app.get('/api/health', (req, res) => {
  res.json({
    ok: true,
    hasOpenAI: !!OPENAI_API_KEY,
    hasHF: !!HF_TOKEN,
    pyannoteLocal: PYANNOTE_LOCAL,
    talknetLocal: TALKNET_LOCAL,
    hfPrimary: HF_DIARIZATION_URL,
    hfFallback: HF_DIARIZATION_FALLBACK_URL || null,
  });
});

app.listen(PORT, () => {
  console.log(`Speech Bubbles API on http://localhost:${PORT}`);
  if (!OPENAI_API_KEY) {
    console.warn('OPENAI_API_KEY not set: translation and AI language detection disabled.');
  }
  if (!HF_TOKEN) {
    console.warn('HF_TOKEN not set: pyannote diarization disabled.');
  }
  if (PYANNOTE_LOCAL) {
    console.log(`Local pyannote mode enabled (python=${PYTHON_BIN}, num_speakers=${PYANNOTE_NUM_SPEAKERS})`);
  }
  if (TALKNET_LOCAL) {
    console.log(`TalkNet ASD mode enabled (python=${TALKNET_PYTHON_BIN})`);
  }
});
