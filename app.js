/**
 * Live Speech Bubbles
 * - Multi-person face tracks with per-person bubbles
 * - Main bubble: v0.1 browser STT (English-first)
 * - Assistant bubble: AI summary (English) or EN translation (non-English)
 * - Speaker assignment: frequency voiceprint (F1/F2/F3 peaks) + lip movement
 */

(function () {
  "use strict";

  const MODEL_BASE = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.14/model";
  const API_BASE = location.port === "3000" ? "http://localhost:3001" : "";
  const FACE_DETECT_INTERVAL_MS = 120;
  const TRANSCRIBE_CHUNK_MS = 2800;
  const MAX_PEOPLE = 4;
  const TRACK_MAX_DIST_PX = 170;
  const TRACK_STALE_MS = 2500;

  const VAD_THRESHOLD = 0.015;
  const VAD_SMOOTH = 0.3;
  const LIP_TALK_THRESHOLD = 0.055;
  const MAIN_BUBBLE_STACK_PX = 80;
  const ASSISTANT_BUBBLE_STACK_PX = 158;

  const video = document.getElementById("video");
  const overlay = document.getElementById("overlay");
  const bubblesContainer = document.getElementById("bubbles");
  const placeholder = document.getElementById("placeholder");
  const btnStart = document.getElementById("btnStart");
  const btnStop = document.getElementById("btnStop");
  const statusEl = document.getElementById("status");
  const vadStatusEl = document.getElementById("vadStatus");
  const sttStatusEl = document.getElementById("sttStatus");
  const langStatusEl = document.getElementById("langStatus");

  let stream = null;
  let audioContext = null;
  let analyser = null;
  let recognition = null;
  let mediaRecorder = null;
  let recorderPullTimer = null;
  let faceDetectionTimer = null;

  let modelsLoaded = false;
  let backendAvailable = false;
  let transcribeBusy = false;

  let isVoiceActive = false;
  let smoothedVolume = 0;
  let currentVoiceprint = null;

  let nextPersonId = 1;
  let people = []; // tracked speakers
  let lastAssignments = []; // [{person, face}]

  function apiUrl(path) {
    return API_BASE ? API_BASE + path : path;
  }

  function setStatus(msg, isError) {
    statusEl.textContent = msg;
    statusEl.classList.toggle("error", !!isError);
  }

  function setPlaceholder(show) {
    placeholder.classList.toggle("hidden", !show);
    video.classList.toggle("hidden", show);
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function avgY(points) {
    if (!points || points.length === 0) return 0;
    let sum = 0;
    for (let i = 0; i < points.length; i++) sum += points[i].y || 0;
    return sum / points.length;
  }

  function mouthOpenness(landmarks) {
    if (!landmarks || !landmarks.getMouth) return 0;
    const mouth = landmarks.getMouth();
    if (!mouth || mouth.length === 0) return 0;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < mouth.length; i++) {
      const p = mouth[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const w = maxX - minX;
    const h = maxY - minY;
    return w > 0 ? h / w : 0;
  }

  function eyeLineY(landmarks, box) {
    if (!landmarks || !landmarks.getLeftEye || !landmarks.getRightEye) {
      return box.y + box.height * 0.4;
    }
    const y = (avgY(landmarks.getLeftEye()) + avgY(landmarks.getRightEye())) / 2;
    return Number.isFinite(y) ? y : box.y + box.height * 0.4;
  }

  function estimateFormant(freqData, sampleRate, lowHz, highHz) {
    const hzPerBin = (sampleRate / 2) / freqData.length;
    const start = Math.max(1, Math.floor(lowHz / hzPerBin));
    const end = Math.min(freqData.length - 2, Math.ceil(highHz / hzPerBin));
    let bestIdx = start;
    let bestVal = -1;
    for (let i = start; i <= end; i++) {
      if (freqData[i] > bestVal) {
        bestVal = freqData[i];
        bestIdx = i;
      }
    }
    return bestIdx * hzPerBin;
  }

  function estimateVoiceprint(freqData, sampleRate) {
    if (!freqData || freqData.length === 0) return null;
    const f1 = estimateFormant(freqData, sampleRate, 200, 1000);
    const f2 = estimateFormant(freqData, sampleRate, 700, 2800);
    const f3 = estimateFormant(freqData, sampleRate, 1700, 3800);
    if (!Number.isFinite(f1) || !Number.isFinite(f2) || !Number.isFinite(f3)) return null;
    return { f1: f1, f2: f2, f3: f3 };
  }

  function voiceDistance(a, b) {
    if (!a || !b) return Infinity;
    return Math.abs(a.f1 - b.f1) * 1.8 + Math.abs(a.f2 - b.f2) + Math.abs(a.f3 - b.f3) * 0.6;
  }

  function blendVoiceprint(oldV, newV, alpha) {
    const a = alpha == null ? 0.25 : alpha;
    if (!oldV) return { f1: newV.f1, f2: newV.f2, f3: newV.f3 };
    return {
      f1: oldV.f1 * (1 - a) + newV.f1 * a,
      f2: oldV.f2 * (1 - a) + newV.f2 * a,
      f3: oldV.f3 * (1 - a) + newV.f3 * a,
    };
  }

  function pushLine(lines, text, maxLines) {
    const clean = (text || "").replace(/\s+/g, " ").trim();
    if (!clean) return;
    lines.push(clean);
    while (lines.length > maxLines) lines.shift();
  }

  function personMainText(p) {
    const interim = (p.interimText || "").trim();
    const stable = p.mainLines.join(" ");
    return (stable + (interim ? " " + interim : "")).trim();
  }

  function clearOverlay() {
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function resizeOverlay() {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h) return;
    overlay.width = w;
    overlay.height = h;
    overlay.style.width = video.clientWidth + "px";
    overlay.style.height = video.clientHeight + "px";
  }

  function prunePeople(nowMs) {
    people = people.filter(function (p) { return nowMs - p.lastSeenMs <= TRACK_STALE_MS; });
  }

  function toFaceMeta(det) {
    const box = det.detection && det.detection.box ? det.detection.box : det.box;
    const lm = det.landmarks;
    return {
      box: box,
      cx: box.x + box.width / 2,
      cy: box.y + box.height / 2,
      eyeY: eyeLineY(lm, box),
      lip: mouthOpenness(lm),
    };
  }

  function createPerson(face, nowMs) {
    return {
      id: nextPersonId++,
      cx: face.cx,
      cy: face.cy,
      box: face.box,
      eyeY: face.eyeY,
      lip: face.lip,
      lastSeenMs: nowMs,
      mainLines: [],
      interimText: "",
      assistantText: "",
      assistantMode: "",
      voiceprint: null,
      lastLang: "",
    };
  }

  function assignFacesToPeople(faceMetas, nowMs) {
    prunePeople(nowMs);
    const assignments = [];
    const used = new Set();

    for (let i = 0; i < faceMetas.length; i++) {
      const f = faceMetas[i];
      let best = null;
      let bestDist = Infinity;
      for (let j = 0; j < people.length; j++) {
        const p = people[j];
        if (used.has(p.id)) continue;
        const dx = p.cx - f.cx;
        const dy = p.cy - f.cy;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < bestDist) {
          bestDist = d;
          best = p;
        }
      }

      let person = null;
      if (best && bestDist <= TRACK_MAX_DIST_PX) {
        person = best;
      } else if (people.length < MAX_PEOPLE) {
        person = createPerson(f, nowMs);
        people.push(person);
      } else {
        person = best || people[0];
      }

      used.add(person.id);
      person.cx = f.cx;
      person.cy = f.cy;
      person.box = f.box;
      person.eyeY = f.eyeY;
      person.lip = f.lip;
      person.lastSeenMs = nowMs;
      assignments.push({ person: person, face: f });
    }

    return assignments;
  }

  function pickActiveSpeaker(assignments) {
    if (!assignments || assignments.length === 0) return null;
    let best = assignments[0].person;
    let bestScore = -1;
    for (let i = 0; i < assignments.length; i++) {
      const p = assignments[i].person;
      const lipScore = clamp((p.lip - LIP_TALK_THRESHOLD) / 0.09, 0, 1);
      let voiceScore = 0;
      if (isVoiceActive && currentVoiceprint && p.voiceprint) {
        const dist = voiceDistance(currentVoiceprint, p.voiceprint);
        voiceScore = clamp(1 - dist / 1400, 0, 1);
      }
      const score = voiceScore * 0.7 + lipScore * 0.3;
      if (score > bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return best;
  }

  function renderBubbles(assignments) {
    bubblesContainer.innerHTML = "";
    if (!assignments || assignments.length === 0) return;

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const cw = video.clientWidth;
    const ch = video.clientHeight;
    if (!vw || !vh || !cw || !ch) return;
    const sx = cw / vw;
    const sy = ch / vh;

    for (let i = 0; i < assignments.length; i++) {
      const a = assignments[i];
      const p = a.person;
      const f = a.face;
      const x = f.cx * sx;
      const eyeYpx = f.eyeY * sy;
      const topFaceY = f.box.y * sy;
      // Keep anchor above top-of-face so bubble cannot slide down over eyes/face.
      const mainAnchorY = Math.max(8, Math.min(eyeYpx - 18, topFaceY - 8));
      const bottomMain = Math.max(10, ch - mainAnchorY + MAIN_BUBBLE_STACK_PX);
      const bottomAssist = Math.max(bottomMain + 62, ch - mainAnchorY + ASSISTANT_BUBBLE_STACK_PX);

      const main = document.createElement("div");
      const mainText = personMainText(p) || (recognition ? "Listening..." : "");
      main.className = "bubble bubble-main" + (mainText ? "" : " empty");
      main.style.left = x + "px";
      main.style.bottom = bottomMain + "px";
      main.style.top = "auto";
      main.style.transform = "translate(-50%, 0) scaleX(-1)";
      const mainSpan = document.createElement("span");
      mainSpan.className = "bubble-text";
      mainSpan.textContent = mainText || "...";
      main.appendChild(mainSpan);
      bubblesContainer.appendChild(main);

      if (p.assistantText) {
        const assist = document.createElement("div");
        const prefix = p.assistantMode === "translation" ? "EN Translation: " : "Gist: ";
        assist.className = "bubble bubble-assistant";
        assist.style.left = x + "px";
        assist.style.bottom = bottomAssist + "px";
        assist.style.top = "auto";
        assist.style.transform = "translate(-50%, 0) scaleX(-1)";
        const aSpan = document.createElement("span");
        aSpan.className = "bubble-text";
        aSpan.textContent = prefix + p.assistantText;
        assist.appendChild(aSpan);
        bubblesContainer.appendChild(assist);
      }
    }
  }

  async function loadFaceModels() {
    if (modelsLoaded) return true;
    if (typeof faceapi === "undefined") {
      setStatus("Face API not loaded. Check script tags.", true);
      return false;
    }
    try {
      setStatus("Loading face + landmark models...");
      await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_BASE);
      await faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_BASE);
      modelsLoaded = true;
      return true;
    } catch (e) {
      setStatus("Failed to load face models: " + e.message, true);
      return false;
    }
  }

  async function detectFaces() {
    if (!video.srcObject || !video.videoWidth || !modelsLoaded) return;
    try {
      const opts = new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.35 });
      let detections = await faceapi.detectAllFaces(video, opts).withFaceLandmarks(true);
      detections = (detections || [])
        .sort(function (a, b) {
          const aa = (a.detection && a.detection.box ? a.detection.box : a.box);
          const bb = (b.detection && b.detection.box ? b.detection.box : b.box);
          return (bb.width * bb.height) - (aa.width * aa.height);
        })
        .slice(0, MAX_PEOPLE);

      resizeOverlay();
      clearOverlay();

      const now = Date.now();
      const faceMetas = detections.map(toFaceMeta);
      lastAssignments = assignFacesToPeople(faceMetas, now);
      renderBubbles(lastAssignments);
    } catch (e) {
      console.warn("Face detection error:", e);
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
    clearOverlay();
    bubblesContainer.innerHTML = "";
    lastAssignments = [];
    people = [];
  }

  function setupVoiceActivityDetection(inputStream) {
    if (audioContext) return;
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioContext.createMediaStreamSource(inputStream);
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.8;
    src.connect(analyser);

    const data = new Uint8Array(analyser.frequencyBinCount);
    function tick() {
      if (!analyser) return;
      analyser.getByteFrequencyData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i];
      const avg = sum / data.length / 255;
      smoothedVolume = smoothedVolume * (1 - VAD_SMOOTH) + avg * VAD_SMOOTH;
      isVoiceActive = smoothedVolume > VAD_THRESHOLD;
      if (isVoiceActive) currentVoiceprint = estimateVoiceprint(data, audioContext.sampleRate);
      vadStatusEl.textContent = "Voice: " + (isVoiceActive ? "Active" : "-");
      vadStatusEl.classList.toggle("active", isVoiceActive);
      requestAnimationFrame(tick);
    }
    tick();
  }

  async function checkBackendHealth() {
    try {
      const res = await fetch(apiUrl("/api/health"));
      if (!res.ok) return false;
      const data = await res.json();
      return !!data.hasOpenAI;
    } catch (e) {
      return false;
    }
  }

  function pickSpeakerForChunk() {
    if (lastAssignments && lastAssignments.length > 0) {
      const active = pickActiveSpeaker(lastAssignments);
      return active || lastAssignments[0].person;
    }
    if (people.length > 0) {
      let newest = people[0];
      for (let i = 1; i < people.length; i++) {
        if (people[i].lastSeenMs > newest.lastSeenMs) newest = people[i];
      }
      return newest;
    }
    return null;
  }

  function stopBackendRecorder() {
    if (recorderPullTimer) {
      clearInterval(recorderPullTimer);
      recorderPullTimer = null;
    }
    if (!mediaRecorder) return;
    try { mediaRecorder.stop(); } catch (e) {}
    mediaRecorder = null;
  }

  async function transcribeChunk(blob) {
    if (!backendAvailable || !blob || blob.size === 0 || transcribeBusy) return;
    transcribeBusy = true;
    try {
      const form = new FormData();
      form.append("audio", blob, "chunk.webm");
      const res = await fetch(apiUrl("/api/transcribe"), { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Transcription failed");

      const p = pickSpeakerForChunk();
      if (!p) return;
      if (currentVoiceprint) p.voiceprint = blendVoiceprint(p.voiceprint, currentVoiceprint, 0.25);

      if (langStatusEl) {
        langStatusEl.textContent = "Detected: " + (data.languageName || data.language || "-");
        langStatusEl.classList.add("detected");
      }

      const lang = (data.language || "en").toLowerCase();
      const transcript = String(data.transcript || "").trim();
      const en = String(data.englishTranscript || "").trim();
      const assistant = String(data.assistantText || "").trim();

      if (lang !== "en") {
        // Non-English backup path: populate main with original/fallback and assistant with EN translation.
        if (transcript) pushLine(p.mainLines, transcript, 6);
        if (assistant) {
          p.assistantText = assistant;
          p.assistantMode = "translation";
        } else if (en) {
          p.assistantText = en;
          p.assistantMode = "translation";
        }
        p.interimText = "";
        setStatus("Non-English detected: translation assistant active.");
      } else {
        // English: keep browser STT main; assistant is gist.
        if (assistant) {
          p.assistantText = assistant;
          p.assistantMode = "summary";
        }
        setStatus("English detected: gist assistant active.");
      }

      sttStatusEl.textContent = "Speaker " + p.id + ": " + ((transcript || en || "").slice(0, 42) || "...");
      sttStatusEl.classList.add("active");
      renderBubbles(lastAssignments);
    } catch (error) {
      console.warn("AI transcription error:", error);
    } finally {
      transcribeBusy = false;
    }
  }

  function startBackendRecorder(inputStream) {
    if (!backendAvailable || mediaRecorder || typeof MediaRecorder === "undefined") return;
    const tracks = inputStream.getAudioTracks();
    if (!tracks || tracks.length === 0) return;

    const audioOnly = new MediaStream([tracks[0]]);
    const baseOpts = { audioBitsPerSecond: 128000 };
    const mimes = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
    let recorder = null;
    for (let i = 0; i < mimes.length; i++) {
      const m = mimes[i];
      if (!MediaRecorder.isTypeSupported(m)) continue;
      try {
        recorder = new MediaRecorder(audioOnly, Object.assign({}, baseOpts, { mimeType: m }));
        break;
      } catch (e) {}
    }
    if (!recorder) recorder = new MediaRecorder(audioOnly, baseOpts);
    mediaRecorder = recorder;

    mediaRecorder.ondataavailable = function (event) {
      if (!event.data || event.data.size === 0) return;
      transcribeChunk(event.data);
    };
    mediaRecorder.onerror = function (event) {
      const msg = event && event.error && event.error.message ? event.error.message : "MediaRecorder error";
      setStatus("Recorder error: " + msg, true);
    };

    try {
      mediaRecorder.start(TRANSCRIBE_CHUNK_MS);
    } catch (e) {
      mediaRecorder.start();
      recorderPullTimer = setInterval(function () {
        if (mediaRecorder && mediaRecorder.state === "recording") {
          try { mediaRecorder.requestData(); } catch (err) {}
        }
      }, TRANSCRIBE_CHUNK_MS);
    }
  }

  function setupSpeechRecognition() {
    const isSecure = window.isSecureContext || location.hostname === "localhost" || location.hostname === "127.0.0.1";
    if (!isSecure) {
      setStatus("Speech recognition needs HTTPS or localhost.", true);
      return;
    }
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setStatus("Speech recognition not supported. Use Chrome.", true);
      return;
    }
    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = "en-US";
    recognition.maxAlternatives = 1;

    recognition.onstart = function () {
      sttStatusEl.textContent = "Transcript: Listening (English v0.1)...";
      sttStatusEl.classList.add("active");
    };

    recognition.onresult = function (e) {
      const p = pickSpeakerForChunk();
      if (!p) return;

      let interim = "";
      let final = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        const t = (r[0] && r[0].transcript) ? r[0].transcript : "";
        if (r.isFinal) final += t;
        else interim += t;
      }
      if (final) pushLine(p.mainLines, final, 6);
      p.interimText = interim.trim();
      if (currentVoiceprint) p.voiceprint = blendVoiceprint(p.voiceprint, currentVoiceprint, 0.2);

      // clear interim for other speakers so only one bubble gets live interim text
      for (let i = 0; i < people.length; i++) {
        if (people[i].id !== p.id) people[i].interimText = "";
      }

      const display = personMainText(p);
      sttStatusEl.textContent = "Speaker " + p.id + ": " + (display.length > 40 ? display.slice(0, 40) + "..." : (display || "-"));
      sttStatusEl.classList.add("active");
      renderBubbles(lastAssignments);
    };

    recognition.onerror = function (e) {
      if (e.error === "no-speech" || e.error === "aborted") return;
      setStatus("Speech error: " + e.error + ". Use Chrome on localhost/HTTPS.", true);
      sttStatusEl.textContent = "Transcript: Error";
    };

    recognition.onend = function () {
      if (stream && stream.active && recognition) {
        try { recognition.start(); } catch (err) {}
      }
    };
  }

  async function start() {
    try {
      setStatus("Requesting camera and microphone...");
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      video.srcObject = stream;
      setPlaceholder(false);

      backendAvailable = await checkBackendHealth();
      if (backendAvailable) setStatus("v0.1 main + AI assistant bubble enabled.");
      else setStatus("v0.1 main enabled. AI assistant unavailable.");

      const ok = await loadFaceModels();
      if (!ok) return;

      setupVoiceActivityDetection(stream);
      setupSpeechRecognition();
      if (recognition) {
        setTimeout(function () {
          if (!recognition || !stream || !stream.active) return;
          try { recognition.start(); } catch (err) {
            setStatus("Could not start speech recognition: " + err.message, true);
          }
        }, 350);
      }
      startBackendRecorder(stream);
      runFaceDetectionLoop();

      btnStart.disabled = true;
      btnStop.disabled = false;
    } catch (e) {
      setStatus("Error: " + (e.message || "Could not access camera/mic."), true);
    }
  }

  function stop() {
    if (recognition) {
      recognition.abort();
      recognition = null;
    }
    stopBackendRecorder();
    if (stream) {
      stream.getTracks().forEach(function (t) { t.stop(); });
      stream = null;
    }
    if (audioContext) {
      audioContext.close();
      audioContext = null;
      analyser = null;
    }
    stopFaceDetectionLoop();

    people = [];
    nextPersonId = 1;
    transcribeBusy = false;
    smoothedVolume = 0;
    isVoiceActive = false;
    currentVoiceprint = null;

    video.srcObject = null;
    setPlaceholder(true);
    btnStart.disabled = false;
    btnStop.disabled = true;
    vadStatusEl.textContent = "Voice: -";
    sttStatusEl.textContent = "Transcript: -";
    if (langStatusEl) {
      langStatusEl.textContent = "Detected: -";
      langStatusEl.classList.remove("detected");
    }
    vadStatusEl.classList.remove("active");
    sttStatusEl.classList.remove("active");
    setStatus("Click \"Start\" to begin.");
  }

  btnStart.addEventListener("click", start);
  btnStop.addEventListener("click", stop);
  video.addEventListener("loadedmetadata", resizeOverlay);
  window.addEventListener("resize", resizeOverlay);
})();
