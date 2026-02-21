/**
 * Live Speech Bubbles MVP
 * - Camera + microphone
 * - Face detection (face-api.js)
 * - Voice activity detection (volume-based)
 * - Speech-to-text (Web Speech API)
 * - Speech bubble above detected face(s)
 */

(function () {
  'use strict';

  const MODEL_BASE = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.14/model';
  const VAD_THRESHOLD = 0.015;
  const VAD_SMOOTH = 0.3;
  const FACE_DETECT_INTERVAL_MS = 150;

  const video = document.getElementById('video');
  const overlay = document.getElementById('overlay');
  const bubblesContainer = document.getElementById('bubbles');
  const placeholder = document.getElementById('placeholder');
  const btnStart = document.getElementById('btnStart');
  const btnStop = document.getElementById('btnStop');
  const statusEl = document.getElementById('status');
  const vadStatusEl = document.getElementById('vadStatus');
  const sttStatusEl = document.getElementById('sttStatus');

  let stream = null;
  let audioContext = null;
  let analyser = null;
  let recognition = null;
  let faceDetectionTimer = null;
  let currentTranscript = '';
  let displayTranscript = '';
  let isVoiceActive = false;
  let smoothedVolume = 0;
  let modelsLoaded = false;

  function setStatus(msg, isError = false) {
    statusEl.textContent = msg;
    statusEl.classList.toggle('error', isError);
  }

  function setPlaceholder(show) {
    placeholder.classList.toggle('hidden', !show);
    video.classList.toggle('hidden', show);
  }

  async function loadFaceModels() {
    if (modelsLoaded) return true;
    if (typeof faceapi === 'undefined') {
      setStatus('Face API not loaded. Check script tags.', true);
      return false;
    }
    try {
      setStatus('Loading face detection models...');
      await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_BASE);
      modelsLoaded = true;
      return true;
    } catch (e) {
      setStatus('Failed to load face models: ' + e.message, true);
      return false;
    }
  }

  function resizeOverlay() {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h) return;
    overlay.width = w;
    overlay.height = h;
    overlay.style.width = video.clientWidth + 'px';
    overlay.style.height = video.clientHeight + 'px';
  }

  // Rectangle overlay intentionally disabled.
  function drawFaces(detections) {
    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    return detections;
  }

  function updateBubbles(detections) {
    bubblesContainer.innerHTML = '';
    if (!detections || detections.length === 0) return;

    const w = video.videoWidth;
    const h = video.videoHeight;
    const cw = video.clientWidth;
    const ch = video.clientHeight;
    const scaleX = cw / w;
    const scaleY = ch / h;

    detections.forEach((det) => {
      const box = det.box;
      const bubble = document.createElement('div');
      const text = displayTranscript || currentTranscript;
      bubble.className = 'bubble' + (text ? '' : ' empty');
      const textSpan = document.createElement('span');
      textSpan.className = 'bubble-text';
      textSpan.textContent = text || (recognition ? 'Listening...' : '...');
      bubble.appendChild(textSpan);
      bubblesContainer.appendChild(bubble);

      const centerX = box.x + box.width / 2;
      const bubbleY = Math.max(8, box.y - 36);
      const x = centerX * scaleX;
      const y = bubbleY * scaleY;

      bubble.style.left = x + 'px';
      bubble.style.top = y + 'px';
      bubble.style.transform = 'translate(-50%, 0) scaleX(-1)';
    });
  }

  async function detectFaces() {
    if (!video.srcObject || !video.videoWidth || !modelsLoaded) return;
    try {
      const opts = new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.5 });
      const detections = await faceapi.detectAllFaces(video, opts);
      resizeOverlay();
      drawFaces(detections);
      updateBubbles(detections);
    } catch (e) {
      console.warn('Face detection error:', e);
    }
  }

  function runFaceDetectionLoop() {
    if (faceDetectionTimer) return;
    function tick() {
      detectFaces();
      faceDetectionTimer = setTimeout(tick, FACE_DETECT_INTERVAL_MS);
    }
    tick();
  }

  function stopFaceDetectionLoop() {
    if (faceDetectionTimer) {
      clearTimeout(faceDetectionTimer);
      faceDetectionTimer = null;
    }
    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    bubblesContainer.innerHTML = '';
  }

  function setupVoiceActivityDetection(inputStream) {
    if (audioContext) return;
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioContext.createMediaStreamSource(inputStream);
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.8;
    src.connect(analyser);

    const data = new Uint8Array(analyser.frequencyBinCount);

    function checkVolume() {
      if (!analyser) return;
      analyser.getByteFrequencyData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i];
      const avg = sum / data.length / 255;
      smoothedVolume = smoothedVolume * (1 - VAD_SMOOTH) + avg * VAD_SMOOTH;
      isVoiceActive = smoothedVolume > VAD_THRESHOLD;
      vadStatusEl.textContent = 'Voice: ' + (isVoiceActive ? 'Active' : '-');
      vadStatusEl.classList.toggle('active', isVoiceActive);
      requestAnimationFrame(checkVolume);
    }
    checkVolume();
  }

  function setupSpeechRecognition() {
    const isSecure = window.isSecureContext || location.hostname === 'localhost' || location.hostname === '127.0.0.1';
    if (!isSecure) {
      setStatus('Speech recognition needs HTTPS or localhost. Open via http://localhost.', true);
      return;
    }
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setStatus('Speech recognition not supported. Use Chrome.', true);
      return;
    }
    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = navigator.language && navigator.language.startsWith('en') ? navigator.language : 'en-US';
    recognition.maxAlternatives = 1;

    recognition.onstart = function () {
      sttStatusEl.textContent = 'Transcript: Listening...';
      sttStatusEl.classList.add('active');
    };

    recognition.onresult = function (e) {
      let interim = '';
      let final = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        const t = (r[0] && r[0].transcript) ? r[0].transcript : '';
        if (r.isFinal) final += t; else interim += t;
      }
      if (final) currentTranscript = (currentTranscript + ' ' + final).trim();
      displayTranscript = (currentTranscript + ' ' + interim).trim();
      sttStatusEl.textContent = 'Transcript: ' + (displayTranscript.length > 40 ? displayTranscript.slice(0, 40) + '...' : displayTranscript || '-');
      sttStatusEl.classList.add('active');
    };

    recognition.onerror = function (e) {
      if (e.error === 'no-speech') return;
      if (e.error === 'aborted') return;
      var msg = e.error === 'network'
        ? 'Speech needs internet (Chrome sends audio to Google). Check connection and firewall.'
        : 'Speech error: ' + e.error + '. Use Chrome on HTTPS or localhost.';
      setStatus(msg, true);
      sttStatusEl.textContent = 'Transcript: Error';
    };

    recognition.onend = function () {
      if (stream && stream.active && recognition) {
        try { recognition.start(); } catch (err) { console.warn('Recognition restart:', err); }
      }
    };
  }

  async function start() {
    try {
      setStatus('Requesting camera and microphone...');
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      video.srcObject = stream;
      setPlaceholder(false);
      setStatus('Loading models...');

      const ok = await loadFaceModels();
      if (!ok) return;

      setStatus('Starting...');
      setupVoiceActivityDetection(stream);
      setupSpeechRecognition();
      if (recognition) {
        setTimeout(function () {
          if (!recognition || !stream || !stream.active) return;
          try {
            recognition.start();
          } catch (err) {
            setStatus('Could not start speech recognition: ' + err.message, true);
          }
        }, 400);
      }
      runFaceDetectionLoop();

      btnStart.disabled = true;
      btnStop.disabled = false;
      setStatus('Speak to see your words in a bubble above your head.');
    } catch (e) {
      setStatus('Error: ' + (e.message || 'Could not access camera/mic.'), true);
    }
  }

  function stop() {
    if (faceDetectionTimer) {
      clearTimeout(faceDetectionTimer);
      faceDetectionTimer = null;
    }
    if (recognition) {
      recognition.abort();
      recognition = null;
    }
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    if (audioContext) {
      audioContext.close();
      audioContext = null;
      analyser = null;
    }
    stopFaceDetectionLoop();
    currentTranscript = '';
    displayTranscript = '';
    video.srcObject = null;
    setPlaceholder(true);
    btnStart.disabled = false;
    btnStop.disabled = true;
    vadStatusEl.textContent = 'Voice: -';
    sttStatusEl.textContent = 'Transcript: -';
    vadStatusEl.classList.remove('active');
    sttStatusEl.classList.remove('active');
    setStatus('Click "Start" to begin.');
  }

  btnStart.addEventListener('click', start);
  btnStop.addEventListener('click', stop);

  video.addEventListener('loadedmetadata', resizeOverlay);
  window.addEventListener('resize', resizeOverlay);
})();
