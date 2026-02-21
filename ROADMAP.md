# Roadmap: Live Speech Bubble Overlay App

## Phase 1: Foundation (MVP)
**Goal**: Single user, one face, one bubble, live transcript.

| Step | Task | Deliverable |
|------|------|-------------|
| 1.1 | Set up project (HTML + JS, or minimal framework) and local dev server | Run app in browser |
| 1.2 | Request camera + microphone access; display video and confirm audio capture | Live video + audio stream |
| 1.3 | Integrate face detection (e.g., face-api.js or MediaPipe) on video frames | Face bounding boxes in real time |
| 1.4 | Draw a single speech bubble above the detected face (static or sample text) | Bubble positioned above head |
| 1.5 | Add voice activity detection (VAD): simple volume threshold or use STT “start/end” events | Know when user is speaking |
| 1.6 | Integrate online speech-to-text (e.g., Web Speech API or cloud STT) | Live transcript text |
| 1.7 | Connect STT output to the bubble; update bubble text as user speaks | End-to-end MVP: speak → bubble text |

## Phase 2: Polish & Robustness
- Improve bubble styling (readable font, contrast, tail).
- Handle no face / multiple faces (e.g., one bubble for “main” or largest face).
- Error handling: no camera/mic, STT errors, unsupported browser.

## Phase 3: Multi-Speaker (Optional)
- Diarization or “active speaker” detection to assign transcript to the correct face.
- Multiple bubbles, one per speaker.

## Phase 4: Deployment & Options
- Deploy to static host or simple backend if needed.
- Optional: configurable STT provider (e.g., switch between Web Speech API and cloud).
- Optional: persist or export transcript.

---

## MVP Tech Choices (Phase 1)

| Component | Choice | Notes |
|-----------|--------|--------|
| Video/Audio | `navigator.mediaDevices.getUserMedia()` | Standard web API |
| Face detection | face-api.js (TensorFlow.js) or MediaPipe Face Detection | Runs in browser |
| Voice detection | Volume-based VAD or SpeechRecognition events | Simple for MVP |
| Speech-to-text | Web Speech API (`SpeechRecognition`) | Free, Chrome; optional fallback to cloud later |
| Rendering | Canvas overlay on `<video>` or HTML/CSS divs over video | Bubbles as divs or canvas |

## Dependencies (MVP)
- face-api.js + TensorFlow.js (or MediaPipe)
- No backend required if using Web Speech API
