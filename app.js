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
  const ASD_CHUNK_MS = 6000;
  const MAX_PEOPLE = 4;
  const TRACK_MAX_DIST_PX = 130;
  const TRACK_STALE_MS = 2500;
  const TRACK_CONFIRM_HITS = 3;
  const SHOW_DEBUG_TAGS = false;

  const VAD_THRESHOLD = 0.015;
  const VAD_SMOOTH = 0.3;
  const LIP_TALK_THRESHOLD = 0.055;
  const LIP_EMA_ALPHA = 0.35;
  const MAIN_BUBBLE_STACK_PX = 120;
  const ASSISTANT_BUBBLE_STACK_PX = 230;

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
  const freqStatusEl = document.getElementById("freqStatus");
  const pitchStatusEl = document.getElementById("pitchStatus");
  const toneStatusEl = document.getElementById("toneStatus");

  let stream = null;
  let audioContext = null;
  let analyser = null;
  let recognition = null;
  let mediaRecorder = null;
  let asdMediaRecorder = null;
  let recorderPullTimer = null;
  let asdPullTimer = null;
  let faceDetectionTimer = null;

  let modelsLoaded = false;
  let backendAvailable = false;
  let transcribeBusy = false;

  let isVoiceActive = false;
  let smoothedVolume = 0;
  let currentVoiceprint = null;
  let currentDominantHz = 0;
  let currentPitchHz = 0;
  let currentToneHz = 0;

  let nextPersonId = 1;
  let people = []; // tracked speakers
  let lastAssignments = []; // [{person, face}]
  let diarizationSpeakerMap = {}; // backend label -> person.id
  let lastLangDetectMs = 0;
  let asdBusy = false;
  let latestTalknet = null;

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

  function blendScalar(oldV, newV, alpha) {
    const a = alpha == null ? 0.25 : alpha;
    if (!Number.isFinite(oldV)) return Number.isFinite(newV) ? newV : 0;
    if (!Number.isFinite(newV)) return oldV;
    return oldV * (1 - a) + newV * a;
  }

  function estimatePitchHz(timeData, sampleRate) {
    if (!timeData || timeData.length < 64) return 0;
    let rms = 0;
    for (let i = 0; i < timeData.length; i++) rms += timeData[i] * timeData[i];
    rms = Math.sqrt(rms / timeData.length);
    if (rms < 0.01) return 0;

    const minHz = 75;
    const maxHz = 350;
    const minOffset = Math.max(2, Math.floor(sampleRate / maxHz));
    const maxOffset = Math.min(timeData.length - 2, Math.floor(sampleRate / minHz));
    let bestOffset = -1;
    let bestCorr = 0;
    for (let offset = minOffset; offset <= maxOffset; offset++) {
      let corr = 0;
      const maxI = timeData.length - offset;
      for (let i = 0; i < maxI; i++) corr += timeData[i] * timeData[i + offset];
      corr /= maxI;
      if (corr > bestCorr) {
        bestCorr = corr;
        bestOffset = offset;
      }
    }
    if (bestOffset <= 0 || bestCorr < 0.01) return 0;
    return sampleRate / bestOffset;
  }

  function estimateToneCentroidHz(freqData, sampleRate) {
    if (!freqData || freqData.length === 0) return 0;
    const hzPerBin = (sampleRate / 2) / freqData.length;
    let weighted = 0;
    let total = 0;
    for (let i = 1; i < freqData.length; i++) {
      const amp = freqData[i];
      weighted += i * hzPerBin * amp;
      total += amp;
    }
    if (total <= 0) return 0;
    return weighted / total;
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
      lipActivity: 0,
      lipWindowEnergy: 0,
      lipTalkFrames: 0,
      lastSeenMs: nowMs,
      mainLines: [],
      interimText: "",
      assistantText: "",
      assistantMode: "",
      voiceprint: null,
      pitchProfileHz: 0,
      toneProfileHz: 0,
      lastLang: "",
      anchorY: null,
      hits: 1,
      confirmed: false,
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
      const lipDelta = Math.max(0, f.lip - LIP_TALK_THRESHOLD);
      person.lipActivity = person.lipActivity * (1 - LIP_EMA_ALPHA) + lipDelta * LIP_EMA_ALPHA;
      person.lipWindowEnergy = person.lipWindowEnergy * 0.88 + lipDelta;
      if (lipDelta > 0.004) person.lipTalkFrames = Math.min(200, (person.lipTalkFrames || 0) + 1);
      else person.lipTalkFrames = Math.max(0, (person.lipTalkFrames || 0) - 1);
      person.hits = Math.min(50, (person.hits || 0) + 1);
      if (!person.confirmed && person.hits >= TRACK_CONFIRM_HITS) person.confirmed = true;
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
      let toneScore = 0;
      if (isVoiceActive && currentPitchHz > 0 && currentToneHz > 0 && p.pitchProfileHz > 0 && p.toneProfileHz > 0) {
        const pitchNorm = Math.abs(currentPitchHz - p.pitchProfileHz) / 130;
        const toneNorm = Math.abs(currentToneHz - p.toneProfileHz) / 1800;
        toneScore = clamp(1 - (pitchNorm * 0.65 + toneNorm * 0.35), 0, 1);
      }
      const activityScore = clamp((p.lipActivity || 0) / 0.08, 0, 1);
      // Lip movement is primary; pitch/tone are weak tie-breakers only.
      const score = activityScore * 0.54 + lipScore * 0.3 + voiceScore * 0.12 + toneScore * 0.04;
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
    const active = pickActiveSpeaker(assignments);
    const chunkTarget = pickSpeakerForChunkFromAssignments(assignments);

    for (let i = 0; i < assignments.length; i++) {
      const a = assignments[i];
      const p = a.person;
      const f = a.face;
      const x = f.cx * sx;
      const eyeYpx = f.eyeY * sy;
      const topFaceY = f.box.y * sy;
      // Keep anchor above top-of-face so bubble cannot slide down over eyes/face.
      const targetAnchorY = Math.max(8, Math.min(eyeYpx - 18, topFaceY - 8));
      if (p.anchorY == null) p.anchorY = targetAnchorY;
      // Smooth anchor to avoid jitter that looks like downward drifting.
      p.anchorY = p.anchorY * 0.75 + targetAnchorY * 0.25;
      const bottomMain = Math.max(10, ch - p.anchorY + MAIN_BUBBLE_STACK_PX);
      const bottomAssist = Math.max(bottomMain + 62, ch - p.anchorY + ASSISTANT_BUBBLE_STACK_PX);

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

      if (SHOW_DEBUG_TAGS) {
        const dbg = document.createElement("div");
        dbg.className = "debug-tag";
        const activeMark = active && active.id === p.id ? " A" : "";
        const chunkMark = chunkTarget && chunkTarget.id === p.id ? " C" : "";
        dbg.textContent =
          "P" + p.id +
          " lip:" + (p.lip || 0).toFixed(3) +
          " act:" + (p.lipActivity || 0).toFixed(3) +
          " win:" + (p.lipWindowEnergy || 0).toFixed(3) +
          " p:" + (p.pitchProfileHz || 0).toFixed(0) +
          " t:" + (p.toneProfileHz || 0).toFixed(0) +
          activeMark + chunkMark;
        dbg.style.left = x + "px";
        dbg.style.bottom = (bottomMain + 58) + "px";
        dbg.style.top = "auto";
        dbg.style.transform = "translate(-50%, 0) scaleX(-1)";
        bubblesContainer.appendChild(dbg);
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
      await faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_BASE);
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
      const opts = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.35, maxResults: MAX_PEOPLE });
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
      if (faceMetas.length > 0) {
        const assigned = assignFacesToPeople(faceMetas, now);
        if (assigned.length <= 1) {
          // With one visible face, suppress transient duplicate tracks.
          lastAssignments = assigned;
        } else {
          const filtered = [];
          let primary = assigned[0];
          let primaryArea = (primary.face.box.width || 0) * (primary.face.box.height || 0);
          for (let i = 1; i < assigned.length; i++) {
            const a = assigned[i];
            const area = (a.face.box.width || 0) * (a.face.box.height || 0);
            if (area > primaryArea) {
              primary = a;
              primaryArea = area;
            }
          }
          for (let i = 0; i < assigned.length; i++) {
            const a = assigned[i];
            if (a.person.id === primary.person.id || a.person.confirmed) filtered.push(a);
          }
          lastAssignments = filtered;
        }
      } else {
        // Keep recent tracks alive briefly to avoid immediate single-person collapse.
        prunePeople(now);
        lastAssignments = people.map(function (p) {
          return {
            person: p,
            face: {
              box: p.box,
              cx: p.cx,
              cy: p.cy,
              eyeY: p.eyeY || (p.box ? p.box.y + p.box.height * 0.4 : 0),
              lip: p.lip || 0,
            },
          };
        });
      }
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
    const timeData = new Float32Array(analyser.fftSize);
    function tick() {
      if (!analyser) return;
      analyser.getByteFrequencyData(data);
      analyser.getFloatTimeDomainData(timeData);
      let sum = 0;
      let peakIdx = 0;
      let peakVal = -1;
      for (let i = 0; i < data.length; i++) {
        sum += data[i];
        if (data[i] > peakVal) {
          peakVal = data[i];
          peakIdx = i;
        }
      }
      const avg = sum / data.length / 255;
      smoothedVolume = smoothedVolume * (1 - VAD_SMOOTH) + avg * VAD_SMOOTH;
      isVoiceActive = smoothedVolume > VAD_THRESHOLD;
      if (isVoiceActive) currentVoiceprint = estimateVoiceprint(data, audioContext.sampleRate);
      const rawPitch = estimatePitchHz(timeData, audioContext.sampleRate);
      const rawTone = estimateToneCentroidHz(data, audioContext.sampleRate);
      if (isVoiceActive && rawPitch > 0) currentPitchHz = blendScalar(currentPitchHz, rawPitch, 0.3);
      else currentPitchHz *= 0.92;
      if (isVoiceActive && rawTone > 0) currentToneHz = blendScalar(currentToneHz, rawTone, 0.25);
      else currentToneHz *= 0.9;
      currentDominantHz = peakIdx * ((audioContext.sampleRate / 2) / data.length);
      vadStatusEl.textContent = "Voice: " + (isVoiceActive ? "Active" : "-");
      vadStatusEl.classList.toggle("active", isVoiceActive);
      if (freqStatusEl) {
        freqStatusEl.textContent = "Freq: " + (isVoiceActive ? Math.round(currentDominantHz) + " Hz" : "—");
      }
      if (pitchStatusEl) {
        pitchStatusEl.textContent = "Pitch: " + (isVoiceActive && currentPitchHz > 0 ? Math.round(currentPitchHz) + " Hz" : "—");
      }
      if (toneStatusEl) {
        toneStatusEl.textContent = "Tone: " + (isVoiceActive && currentToneHz > 0 ? Math.round(currentToneHz) + " Hz" : "—");
      }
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

  async function detectLanguageFromText(text) {
    const clean = String(text || "").trim();
    if (!backendAvailable || !clean) return;
    const now = Date.now();
    if (now - lastLangDetectMs < 1200) return;
    lastLangDetectMs = now;
    try {
      const res = await fetch(apiUrl("/api/detect-language"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean.slice(0, 500) }),
      });
      if (!res.ok) return;
      const data = await res.json();
      if (langStatusEl) {
        langStatusEl.textContent = "Detected: " + (data.name || data.language || "-");
        langStatusEl.classList.add("detected");
      }
    } catch (e) {
      // Ignore transient language detection errors.
    }
  }

  function pickSpeakerForChunk() {
    const byChunk = pickSpeakerForChunkFromAssignments(lastAssignments);
    if (byChunk) return byChunk;
    return pickSpeakerByLipOnly(lastAssignments);
  }

  function pickSpeakerByLipOnly(assignments) {
    if (!assignments || assignments.length === 0) return null;
    let best = null;
    let bestScore = -1;
    for (let i = 0; i < assignments.length; i++) {
      const p = assignments[i].person;
      const recency = Date.now() - p.lastSeenMs;
      if (recency > 1200) continue;
      const score =
        (p.lipWindowEnergy || 0) * 1.2 +
        (p.lipActivity || 0) * 1.1 +
        Math.min(1, (p.lipTalkFrames || 0) / 8) * 0.6 +
        Math.max(0, p.lip - LIP_TALK_THRESHOLD) * 0.4;
      if (score > bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return best;
  }

  function pickSpeakerByPitchTone(assignments) {
    if (!assignments || assignments.length === 0) return null;
    if (!(currentPitchHz > 0 || currentToneHz > 0 || currentDominantHz > 0)) return null;
    let best = null;
    let bestScore = -1;
    const highNow = (currentToneHz || currentDominantHz) > 900 || currentPitchHz > 180;
    for (let i = 0; i < assignments.length; i++) {
      const p = assignments[i].person;
      const recency = Date.now() - p.lastSeenMs;
      if (recency > 1200) continue;
      let score = 0;
      if (currentPitchHz > 0 && p.pitchProfileHz > 0) {
        score += clamp(1 - Math.abs(currentPitchHz - p.pitchProfileHz) / 130, 0, 1) * 0.55;
      }
      if (currentToneHz > 0 && p.toneProfileHz > 0) {
        score += clamp(1 - Math.abs(currentToneHz - p.toneProfileHz) / 1800, 0, 1) * 0.35;
      }
      if (currentDominantHz > 0 && p.toneProfileHz > 0) {
        score += clamp(1 - Math.abs(currentDominantHz - p.toneProfileHz) / 1800, 0, 1) * 0.1;
      }
      // Simple high-vs-low class bonus.
      if (p.toneProfileHz > 0 || p.pitchProfileHz > 0) {
        const highP = (p.toneProfileHz || 0) > 900 || (p.pitchProfileHz || 0) > 180;
        if (highP === highNow) score += 0.08;
      }
      if (score > bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return bestScore >= 0.08 ? best : null;
  }

  function pickSpeakerByTalkNet(assignments) {
    if (!assignments || assignments.length === 0 || !latestTalknet || !latestTalknet.active) return null;
    const label = String(latestTalknet.label || "").trim();
    if (label) {
      const mappedId = diarizationSpeakerMap[label];
      if (mappedId) {
        for (let i = 0; i < assignments.length; i++) {
          const p = assignments[i].person;
          if (p.id === mappedId && (Date.now() - p.lastSeenMs) < 1500) return p;
        }
      }
    }
    let best = null;
    let bestDist = Infinity;
    if (latestTalknet.center && Number.isFinite(latestTalknet.center.x) && Number.isFinite(latestTalknet.center.y)) {
      for (let i = 0; i < assignments.length; i++) {
        const a = assignments[i];
        const dx = a.face.cx - latestTalknet.center.x;
        const dy = a.face.cy - latestTalknet.center.y;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < bestDist) {
          bestDist = d;
          best = a.person;
        }
      }
    }
    if (!best) best = pickSpeakerByLipOnly(assignments);
    if (best && label) diarizationSpeakerMap[label] = best.id;
    return best || null;
  }

  function resolveSpeakerByTwoOfThree(assignments) {
    const lip = pickSpeakerByLipOnly(assignments);
    const tone = pickSpeakerByPitchTone(assignments);
    const talknet = pickSpeakerByTalkNet(assignments);
    const votes = [lip, tone, talknet].filter(Boolean);
    if (votes.length === 0) return null;

    const counts = {};
    for (let i = 0; i < votes.length; i++) {
      const id = votes[i].id;
      counts[id] = (counts[id] || 0) + 1;
    }
    let bestId = null;
    let bestCount = 0;
    for (const k in counts) {
      if (counts[k] > bestCount) {
        bestCount = counts[k];
        bestId = Number(k);
      }
    }
    if (bestCount >= 2) {
      for (let i = 0; i < assignments.length; i++) {
        if (assignments[i].person.id === bestId) return assignments[i].person;
      }
    }
    // If no 2/3 majority, fallback to lip (most stable visual cue).
    return lip || tone || talknet || pickSpeakerForChunkFromAssignments(assignments);
  }

  function pickSpeakerWithDiarizationHint(label) {
    const hint = String(label || "").trim();
    if (!hint) return pickSpeakerForChunk();

    const mappedId = diarizationSpeakerMap[hint];
    let mappedPerson = null;
    if (mappedId) {
      for (let i = 0; i < people.length; i++) {
        const p = people[i];
        if (p.id === mappedId && (Date.now() - p.lastSeenMs) < 1500) {
          mappedPerson = p;
          break;
        }
      }
    }

    const picked = pickSpeakerForChunk();
    if (mappedPerson && picked) {
      const mappedEnergy = (mappedPerson.lipWindowEnergy || 0) + (mappedPerson.lipActivity || 0);
      const pickedEnergy = (picked.lipWindowEnergy || 0) + (picked.lipActivity || 0);
      if (mappedEnergy >= pickedEnergy * 0.85) return mappedPerson;
    }
    if (picked) diarizationSpeakerMap[hint] = picked.id;
    return mappedPerson || picked;
  }

  function pickSpeakerForChunkFromAssignments(assignments) {
    if (assignments && assignments.length > 0) {
      let byLip = null;
      let byLipScore = -1;
      for (let i = 0; i < assignments.length; i++) {
        const p = assignments[i].person;
        const recency = Date.now() - p.lastSeenMs;
        if (recency > 900) continue;
        let toneMatch = 0;
        if (currentPitchHz > 0 && currentToneHz > 0 && p.pitchProfileHz > 0 && p.toneProfileHz > 0) {
          const pitchNorm = Math.abs(currentPitchHz - p.pitchProfileHz) / 130;
          const toneNorm = Math.abs(currentToneHz - p.toneProfileHz) / 1800;
          toneMatch = clamp(1 - (pitchNorm * 0.65 + toneNorm * 0.35), 0, 1);
        }
        const s =
          (p.lipWindowEnergy || 0) * 1.2 +
          (p.lipActivity || 0) +
          Math.max(0, p.lip - LIP_TALK_THRESHOLD) * 0.5 +
          toneMatch * 0.35;
        if (s > byLipScore) {
          byLipScore = s;
          byLip = p;
        }
      }
      if (byLip && byLipScore > 0.015) return byLip;
      const active = pickActiveSpeaker(assignments);
      return active || assignments[0].person;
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

  async function asdChunk(blob) {
    if (!backendAvailable || !blob || blob.size === 0 || asdBusy) return;
    asdBusy = true;
    try {
      const form = new FormData();
      form.append("video", blob, "clip.webm");
      const res = await fetch(apiUrl("/api/asd"), { method: "POST", body: form });
      if (!res.ok) return;
      const data = await res.json();
      const t = data && data.talknet ? data.talknet : null;
      if (!t) return;
      latestTalknet = {
        active: !!t.active,
        label: String(t.label || "").trim(),
        score: Number(t.score || 0),
        center: t.center && Number.isFinite(t.center.x) && Number.isFinite(t.center.y)
          ? { x: Number(t.center.x), y: Number(t.center.y) }
          : null,
      };
    } catch (e) {
      // TalkNet is optional; ignore transient failures.
    } finally {
      asdBusy = false;
    }
  }

  function startAsdRecorder(inputStream) {
    if (!backendAvailable || asdMediaRecorder || typeof MediaRecorder === "undefined") return;
    const vTracks = inputStream.getVideoTracks();
    const aTracks = inputStream.getAudioTracks();
    if (!vTracks || vTracks.length === 0 || !aTracks || aTracks.length === 0) return;
    const avStream = new MediaStream([vTracks[0], aTracks[0]]);
    const mimes = ["video/webm;codecs=vp8,opus", "video/webm", "video/mp4"];
    let rec = null;
    for (let i = 0; i < mimes.length; i++) {
      const m = mimes[i];
      if (!MediaRecorder.isTypeSupported(m)) continue;
      try {
        rec = new MediaRecorder(avStream, { mimeType: m, videoBitsPerSecond: 500000, audioBitsPerSecond: 96000 });
        break;
      } catch (e) {}
    }
    if (!rec) return;
    asdMediaRecorder = rec;
    asdMediaRecorder.ondataavailable = function (event) {
      if (!event.data || event.data.size === 0) return;
      asdChunk(event.data);
    };
    try {
      asdMediaRecorder.start(ASD_CHUNK_MS);
    } catch (e) {
      asdMediaRecorder.start();
      asdPullTimer = setInterval(function () {
        if (asdMediaRecorder && asdMediaRecorder.state === "recording") {
          try { asdMediaRecorder.requestData(); } catch (_) {}
        }
      }, ASD_CHUNK_MS);
    }
  }

  function stopAsdRecorder() {
    if (asdPullTimer) {
      clearInterval(asdPullTimer);
      asdPullTimer = null;
    }
    if (!asdMediaRecorder) return;
    try { asdMediaRecorder.stop(); } catch (e) {}
    asdMediaRecorder = null;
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

      const p = resolveSpeakerByTwoOfThree(lastAssignments);
      if (!p) return;
      if (currentVoiceprint) p.voiceprint = blendVoiceprint(p.voiceprint, currentVoiceprint, 0.25);
      if (currentPitchHz > 0) p.pitchProfileHz = blendScalar(p.pitchProfileHz, currentPitchHz, 0.22);
      if (currentToneHz > 0) p.toneProfileHz = blendScalar(p.toneProfileHz, currentToneHz, 0.2);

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

      const talknetSuffix = latestTalknet && latestTalknet.label ? (" [" + latestTalknet.label + "]") : "";
      sttStatusEl.textContent = "Speaker " + p.id + talknetSuffix + ": " + ((transcript || en || "").slice(0, 42) || "...");
      sttStatusEl.classList.add("active");
      for (let i = 0; i < people.length; i++) {
        if (people[i].id === p.id) people[i].lipWindowEnergy *= 0.25;
        else people[i].lipWindowEnergy *= 0.6;
      }
      renderBubbles(lastAssignments);
    } catch (error) {
      console.warn("AI transcription error:", error);
      setStatus("AI audio transcription failed (network). Using browser STT fallback.", true);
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
      const p = resolveSpeakerByTwoOfThree(lastAssignments);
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
      if (final) detectLanguageFromText(final);
      if (!final && interim && interim.trim().length > 10) detectLanguageFromText(interim);
      p.interimText = interim.trim();
      if (currentVoiceprint) p.voiceprint = blendVoiceprint(p.voiceprint, currentVoiceprint, 0.2);
      if (currentPitchHz > 0) p.pitchProfileHz = blendScalar(p.pitchProfileHz, currentPitchHz, 0.16);
      if (currentToneHz > 0) p.toneProfileHz = blendScalar(p.toneProfileHz, currentToneHz, 0.15);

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
      startAsdRecorder(stream);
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
    stopAsdRecorder();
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
    diarizationSpeakerMap = {};
    latestTalknet = null;
    asdBusy = false;
    transcribeBusy = false;
    smoothedVolume = 0;
    isVoiceActive = false;
    currentVoiceprint = null;
    currentDominantHz = 0;
    currentPitchHz = 0;
    currentToneHz = 0;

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
    if (freqStatusEl) freqStatusEl.textContent = "Freq: —";
    if (pitchStatusEl) pitchStatusEl.textContent = "Pitch: —";
    if (toneStatusEl) toneStatusEl.textContent = "Tone: —";
    vadStatusEl.classList.remove("active");
    sttStatusEl.classList.remove("active");
    setStatus("Click \"Start\" to begin.");
  }

  btnStart.addEventListener("click", start);
  btnStop.addEventListener("click", stop);
  video.addEventListener("loadedmetadata", resizeOverlay);
  window.addEventListener("resize", resizeOverlay);
})();
