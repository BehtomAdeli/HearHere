/**
 * Backend API for Live Speech Bubbles
 * - POST /api/detect-language  { text } -> { language, name? }
 * - POST /api/translate        { text, targetLang, sourceLang? } -> { translatedText }
 * - POST /api/transcribe        multipart audio file -> { transcript, language, englishTranscript?, languageName }
 * Uses OpenAI (Whisper + Chat) when OPENAI_API_KEY is set.
 */

import 'dotenv/config';
import { Readable } from 'stream';
import express from 'express';
import cors from 'cors';
import multer from 'multer';
import OpenAI, { toFile } from 'openai';

const app = express();
app.use(cors());
app.use(express.json());

const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 25 * 1024 * 1024 } });

const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const openai = OPENAI_API_KEY ? new OpenAI({ apiKey: OPENAI_API_KEY }) : null;

const PORT = process.env.PORT || 3001;

// Language names for display
const LANGUAGE_NAMES = {
  en: 'English', es: 'Spanish', fr: 'French', de: 'German', it: 'Italian',
  pt: 'Portuguese', ru: 'Russian', zh: 'Chinese', ja: 'Japanese', ko: 'Korean',
  ar: 'Arabic', hi: 'Hindi', nl: 'Dutch', pl: 'Polish', tr: 'Turkish',
};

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

app.post('/api/detect-language', async (req, res) => {
  try {
    const { text } = req.body || {};
    if (!text || typeof text !== 'string') {
      return res.status(400).json({ error: 'Missing or invalid "text"' });
    }
    if (!openai) {
      return res.json({ language: 'en', name: 'English', mock: true });
    }
    const language = await detectWithAI(text);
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

    const transcription = await openai.audio.transcriptions.create({
      file,
      model: 'whisper-1',
      response_format: 'verbose_json',
    });
    const text = (transcription.text || '').trim();
    if (!text) {
      return res.json({ transcript: '', language: 'en', languageName: 'English' });
    }

    const language = await detectWithAI(text);
    const langName = LANGUAGE_NAMES[language] || language || 'English';
    let englishTranscript = null;
    if (language && language !== 'en') {
      englishTranscript = await translateWithAI(text, 'en', language);
    }

    res.json({
      transcript: text,
      language: language || 'en',
      languageName: langName,
      englishTranscript: englishTranscript === null ? undefined : (englishTranscript || text),
    });
  } catch (e) {
    console.error('transcribe', e);
    res.status(500).json({ error: e.message || 'Transcription failed' });
  }
});

app.get('/api/health', (req, res) => {
  res.json({ ok: true, hasOpenAI: !!OPENAI_API_KEY });
});

app.listen(PORT, () => {
  console.log(`Speech Bubbles API on http://localhost:${PORT}`);
  if (!OPENAI_API_KEY) {
    console.warn('OPENAI_API_KEY not set: translation and AI language detection disabled.');
  }
});
