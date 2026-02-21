/**
 * Live Speech Bubbles v0.2
 * Uses backend Whisper transcription + AI language detection/translation.
 */
(function () {
  "use strict";

  const APP_VERSION = "0.2";
  const PREVIOUS_VERSION = "0.1";
  const API_BASE = location.port === "3000" ? "http://localhost:3001" : "";

  const MODEL_BASE = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.14/model";
  const FACE_DETECT_INTERVAL_MS = 120;
  const TRANSCRIBE_CHUNK_MS = 2500;
  const MAX_PEOPLE = 4;
  const PERSON_TTL_MS = 2400;
  const MAX_LINES = 6;

  const VAD_THRESHOLD = 0.015;
  const VAD_SMOOTH = 0.3;
  const MOUTH_TALK_THRESHOLD = 0.055;

  const PERSON_COLORS = [
    { bg: "#3f2b58", border: "#c792ea", text: "#f3eaff" },
    { bg: "#1f3a5f", border: "#82aaff", text: "#e8f1ff" },
    { bg: "#244d47", border: "#7dd3b0", text: "#e8fff7" },
    { bg: "#5a3e1b", border: "#f6ad55", text: "#fff5e8" },
  ];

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
  let mediaRecorder = null;
  let detectTimer = null;
  let modelsLoaded = false;
  let transcribeBusy = false;

  let isVoiceActive = false;
  let smoothedVolume = 0;
  let currentVoiceprint = null;

  let people = [];
  let nextPersonId = 1;
  let activePersonId = null;
  let lastAssignments = [];

  function apiUrl(path) {
    return API_BASE ? API_BASE + path : path;
  }

  function setStatus(msg, isError = false) {
    statusEl.textContent = msg;
    statusEl.classList.toggle("error", isError);
  }

  function setPlaceholder(show) {
    placeholder.classList.toggle("hidden", !show);
    video.classList.toggle("hidden", show);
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

  function clearOverlay() {
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function clamp(v, min, max) {
    return Math.max(min, Math.min(max, v));
  }

  function averageY(points) {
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
      return box.y + box.height * 0.42;
    }
    const yLeft = averageY(landmarks.getLeftEye());
    const yRight = averageY(landmarks.getRightEye());
    const y = (yLeft + yRight) / 2;
    return Number.isFinite(y) ? y : box.y + box.height * 0.42;
  }

  function pushTranscriptLine(lines, text) {
    const line = (text || "").replace(/\s+/g, " ").trim();
    if (!line) return;
    lines.push(line);
    while (lines.length > MAX_LINES) lines.shift();
  }

  function getPersonDisplayText(person) {
    const lines = person.lines.slice();
    const interim = (person.interim || "").replace(/\s+/g, " ").trim();
    if (interim) lines.push(interim);
    while (lines.length > MAX_LINES) lines.shift();
    return lines.join("\n");
  }

  function colorForPerson(personId) {
    return PERSON_COLORS[(personId - 1) % PERSON_COLORS.length];
  }

  function estimateFormant(freqData, sampleRate, lowHz, highHz) {
    const nyquist = sampleRate / 2;
    const hzPerBin = nyquist / freqData.length;
    const start = Math.max(1, Math.floor(lowHz / hzPerBin));
    const end = Math.min(freqData.length - 2, Math.ceil(highHz / hzPerBin));
    let bestBin = start;
    let bestMag = -1;
    for (let i = start; i <= end; i++) {
      const mag = freqData[i];
      if (mag > bestMag) {
        bestMag = mag;
        bestBin = i;
      }
    }
    return bestBin * hzPerBin;
  }

  function estimateVoiceprint(freqData, sampleRate) {
    if (!freqData || freqData.length === 0) return null;
    const f1 = estimateFormant(freqData, sampleRate, 200, 1000);
    const f2 = estimateFormant(freqData, sampleRate, 700, 2800);
    const f3 = estimateFormant(freqData, sampleRate, 1700, 3800);
    if (!Number.isFinite(f1) || !Number.isFinite(f2) || !Number.isFinite(f3)) return null;
    return { f1: f1, f2: f2, f3: f3 };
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

  function voiceDistance(a, b) {
    if (!a || !b) return Infinity;
    return Math.abs(a.f1 - b.f1) * 1.8 + Math.abs(a.f2 - b.f2) + Math.abs(a.f3 - b.f3) * 0.6;
  }

  function ensurePeoplePruned(nowMs) {
    people = people.filter(function (p) {
      return nowMs - p.lastSeenMs <= PERSON_TTL_MS;
    });
    if (activePersonId != null && !people.some(function (p) { return p.id === activePersonId; })) {
      activePersonId = null;
    }
  }

  function createPersonFromDetection(meta, nowMs) {
    const person = {
      id: nextPersonId++,
      x: meta.cx,
      y: meta.cy,
      mar: meta.mar,
      eyeY: meta.eyeY,
      box: meta.box,
      lastSeenMs: nowMs,
      lines: [],
      interim: "",
      voiceprint: null,
    };
    people.push(person);
    return person;
  }

  function associateDetections(detections, nowMs) {
    ensurePeoplePruned(nowMs);
    const usedPersonIds = new Set();
    const assignments = [];

    const metas = detections.map(function (det) {
      const box = det.detection && det.detection.box ? det.detection.box : det.box;
      return {
        box: box,
        landmarks: det.landmarks,
        cx: box.x + box.width / 2,
        cy: box.y + box.height / 2,
        mar: mouthOpenness(det.landmarks),
        eyeY: eyeLineY(det.landmarks, box),
      };
    });

    metas.forEach(function (meta) {
      let best = null;
      let bestDist = Infinity;
      for (let i = 0; i < people.length; i++) {
        const p = people[i];
        if (usedPersonIds.has(p.id)) continue;
        const dx = p.x - meta.cx;
        const dy = p.y - meta.cy;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < bestDist) {
          bestDist = dist;
          best = p;
        }
      }

      let person = null;
      if (best && bestDist < 150) person = best;
      else if (people.length < MAX_PEOPLE) person = createPersonFromDetection(meta, nowMs);
      else person = best || people[0];

      usedPersonIds.add(person.id);
      person.x = meta.cx;
      person.y = meta.cy;
      person.mar = meta.mar;
      person.eyeY = meta.eyeY;
      person.box = meta.box;
      person.lastSeenMs = nowMs;
      assignments.push({ meta: meta, person: person });
    });
    return assignments;
  }

  function pickActiveSpeaker(assignments) {
    if (!assignments || assignments.length === 0) return null;
    let bestPerson = assignments[0].person;
    let bestScore = -1;
    for (let i = 0; i < assignments.length; i++) {
      const p = assignments[i].person;
      const lipScore = clamp((p.mar - MOUTH_TALK_THRESHOLD) / 0.09, 0, 1);
      let voiceScore = 0;
      if (isVoiceActive && currentVoiceprint && p.voiceprint) {
        const dist = voiceDistance(currentVoiceprint, p.voiceprint);
        voiceScore = clamp(1 - dist / 1400, 0, 1);
      }
      const score = voiceScore * 0.7 + lipScore * 0.3;
      if (score > bestScore) {
        bestScore = score;
        bestPerson = p;
      }
    }
    return bestPerson;
  }

  function updateBubbles(assignments) {
    bubblesContainer.innerHTML = "";
    if (!assignments || assignments.length === 0) return;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const cw = video.clientWidth;
    const ch = video.clientHeight;
    if (!vw || !vh || !cw || !ch) return;
    const scaleX = cw / vw;
    const scaleY = ch / vh;

    assignments.forEach(function (item) {
      const meta = item.meta;
      const person = item.person;
      const text = getPersonDisplayText(person);
      const colors = colorForPerson(person.id);
      const bubble = document.createElement("div");
      bubble.className = "bubble" + (text ? "" : " empty");
      if (activePersonId === person.id && text) bubble.classList.add("bubble-active");
      bubble.style.setProperty("--person-bg", colors.bg);
      bubble.style.setProperty("--person-border", colors.border);
      bubble.style.setProperty("--person-text", colors.text);

      const textSpan = document.createElement("span");
      textSpan.className = "bubble-text";
      textSpan.textContent = text || "Listening...";
      bubble.appendChild(textSpan);
      bubblesContainer.appendChild(bubble);

      const centerX = (meta.box.x + meta.box.width / 2) * scaleX;
      const eyeMarkerY = (meta.eyeY - 16) * scaleY;
      const fallbackTopFaceY = (meta.box.y - 12) * scaleY;
      const anchorY = Math.max(12, Math.min(eyeMarkerY, fallbackTopFaceY));

      bubble.style.left = centerX + "px";
      bubble.style.bottom = (ch - anchorY) + "px";
      bubble.style.top = "auto";
      bubble.style.transform = "translate(-50%, 0) scaleX(-1)";
    });
  }

  async function loadFaceModels() {
    if (modelsLoaded) return true;
    if (typeof faceapi === "undefined") {
      setStatus("Face API not loaded. Check script tags.", true);
      return false;
    }
    try {
      setStatus("Loading face models...");
      await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_BASE);
      await faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_BASE);
      modelsLoaded = true;
      return true;
    } catch (error) {
      setStatus("Failed to load face models: " + error.message, true);
      return false;
    }
  }

  async function detectFaces() {
    if (!video.srcObject || !video.videoWidth || !modelsLoaded) return;
    try {
      const opts = new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.5 });
      let detections = await faceapi.detectAllFaces(video, opts).withFaceLandmarks(true);
      detections = (detections || []).sort(function (a, b) {
        const ax = (a.detection && a.detection.box ? a.detection.box.x : a.box.x) || 0;
        const bx = (b.detection && b.detection.box ? b.detection.box.x : b.box.x) || 0;
        return ax - bx;
      }).slice(0, MAX_PEOPLE);
      resizeOverlay();
      clearOverlay();
      const now = Date.now();
      lastAssignments = associateDetections(detections, now);
      const active = pickActiveSpeaker(lastAssignments);
      activePersonId = active ? active.id : (lastAssignments[0] ? lastAssignments[0].person.id : null);
      updateBubbles(lastAssignments);
    } catch (error) {
      console.warn("Face detection error:", error);
    }
  }

  function runFaceLoop() {
    if (detectTimer) return;
    function tick() {
      detectFaces();
      detectTimer = setTimeout(tick, FACE_DETECT_INTERVAL_MS);
    }
    tick();
  }

  function stopFaceLoop() {
    if (detectTimer) {
      clearTimeout(detectTimer);
      detectTimer = null;
    }
    clearOverlay();
    bubblesContainer.innerHTML = "";
    lastAssignments = [];
  }

  function setupVoiceActivityDetection(inputStream) {
    if (audioContext) return;
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioContext.createMediaStreamSource(inputStream);
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.75;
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

  function findPersonById(id) {
    for (let i = 0; i < people.length; i++) {
      if (people[i].id === id) return people[i];
    }
    return null;
  }

  function currentSpeaker() {
    if (activePersonId != null) {
      const p = findPersonById(activePersonId);
      if (p) return p;
    }
    if (lastAssignments.length > 0) return lastAssignments[0].person;
    if (people.length > 0) return people[0];
    return null;
  }

  async function transcribeChunk(blob, personId) {
    if (!blob || blob.size === 0 || transcribeBusy) return;
    transcribeBusy = true;
    try {
      const form = new FormData();
      form.append("audio", blob, "chunk.webm");
      const res = await fetch(apiUrl("/api/transcribe"), { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Transcription failed");

      const person = findPersonById(personId) || currentSpeaker();
      if (!person) return;
      const text = ((data.englishTranscript != null ? data.englishTranscript : data.transcript) || "").trim();
      if (!text) return;

      pushTranscriptLine(person.lines, text);
      person.interim = "";
      if (currentVoiceprint) person.voiceprint = blendVoiceprint(person.voiceprint, currentVoiceprint, 0.25);

      const langName = data.languageName || data.language || "Unknown";
      sttStatusEl.textContent = "Speaker " + person.id + ": " + (text.length > 42 ? text.slice(0, 42) + "..." : text);
      sttStatusEl.classList.add("active");
      if (langStatusEl) {
        langStatusEl.textContent = "Detected: " + langName;
        langStatusEl.classList.add("detected");
      }
      updateBubbles(lastAssignments);
    } catch (error) {
      setStatus("AI transcription error: " + (error.message || error), true);
      sttStatusEl.textContent = "Transcript: Error";
    } finally {
      transcribeBusy = false;
    }
  }

  function startBackendTranscription(inputStream) {
    if (mediaRecorder) return;
    let opts = { audioBitsPerSecond: 128000 };
    if (MediaRecorder.isTypeSupported("audio/webm;codecs=opus")) {
      opts.mimeType = "audio/webm;codecs=opus";
    }
    try {
      mediaRecorder = new MediaRecorder(inputStream, opts);
    } catch (err) {
      mediaRecorder = new MediaRecorder(inputStream);
    }
    mediaRecorder.ondataavailable = function (event) {
      const speaker = currentSpeaker();
      const who = speaker ? speaker.id : null;
      if (!who || !event.data || event.data.size === 0) return;
      transcribeChunk(event.data, who);
    };
    mediaRecorder.start(TRANSCRIBE_CHUNK_MS);
    sttStatusEl.textContent = "Transcript: Listening (Whisper AI)...";
    sttStatusEl.classList.add("active");
  }

  function stopBackendTranscription() {
    if (!mediaRecorder) return;
    try { mediaRecorder.stop(); } catch (e) {}
    mediaRecorder = null;
  }

  async function checkBackendHealth() {
    try {
      const res = await fetch(apiUrl("/api/health"));
      if (!res.ok) throw new Error("Backend unavailable");
      const data = await res.json();
      if (!data.hasOpenAI) {
        setStatus("Backend running but OPENAI_API_KEY is missing. Add key in server/.env", true);
        return false;
      }
      return true;
    } catch (error) {
      setStatus("Backend not reachable at " + apiUrl("/api/health") + ". Start server first.", true);
      return false;
    }
  }

  async function start() {
    try {
      setStatus("Checking AI backend...");
      const backendReady = await checkBackendHealth();
      if (!backendReady) return;

      setStatus("Requesting camera and microphone...");
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      video.srcObject = stream;
      setPlaceholder(false);

      const ok = await loadFaceModels();
      if (!ok) return;

      setupVoiceActivityDetection(stream);
      startBackendTranscription(stream);
      runFaceLoop();

      btnStart.disabled = true;
      btnStop.disabled = false;
      setStatus("v" + APP_VERSION + " ready. Whisper + AI detect/translate active (baseline v" + PREVIOUS_VERSION + ").");
    } catch (error) {
      setStatus("Error: " + (error.message || "Could not access camera/mic."), true);
    }
  }

  function stop() {
    stopBackendTranscription();
    if (stream) {
      stream.getTracks().forEach(function (t) { t.stop(); });
      stream = null;
    }
    if (audioContext) {
      audioContext.close();
      audioContext = null;
      analyser = null;
    }
    stopFaceLoop();

    people = [];
    nextPersonId = 1;
    activePersonId = null;
    isVoiceActive = false;
    smoothedVolume = 0;
    currentVoiceprint = null;
    transcribeBusy = false;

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
    setStatus("Click \"Start\" to begin. v" + APP_VERSION + " (baseline v" + PREVIOUS_VERSION + ").");
  }

  btnStart.addEventListener("click", start);
  btnStop.addEventListener("click", stop);
  video.addEventListener("loadedmetadata", resizeOverlay);
  window.addEventListener("resize", resizeOverlay);
})();
