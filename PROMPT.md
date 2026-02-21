# Product Prompt: Live Speech Bubble Overlay App

## Overview
Build an application that captures live video from the user's camera, detects human faces in the frame, captures audio from the microphone, detects when a human voice is speaking, transcribes that speech to text in real time, and displays the transcript in a speech bubble anchored above each speaker's head—creating a comic-style or subtitle overlay experience.

## Core Requirements

### 1. Video Input
- **Source**: Real-time video stream from the device camera (webcam).
- **Access**: Use standard media APIs (e.g., `getUserMedia`) to request camera access with user permission.
- **Display**: Render the live video feed in the app (e.g., in a `<video>` element or canvas).

### 2. Face Recognition / Detection
- **Task**: Detect and locate human faces in each video frame (or at a reasonable frame rate).
- **Output**: For each face, obtain at least:
  - Bounding box (position and size) so the face can be localized on screen.
  - Optionally: a stable identifier so the same person can be tracked across frames (for assigning speech to the correct bubble).
- **Constraint**: Must run in real time with minimal latency so bubbles stay aligned with faces.

### 3. Audio Input & Human Voice Detection
- **Source**: Audio stream from the same device’s microphone (or from the same session as the video).
- **Requirement**: Analyze the audio to determine **whether a human voice is present** (voice activity detection / VAD).
- **Purpose**: Only when voice is detected should the app send audio to speech-to-text and update transcripts, reducing spurious transcriptions and improving UX.

### 4. Speech-to-Text (Online Transcripts)
- **Input**: Audio segments where human voice has been detected.
- **Process**: Use a **speech-to-text** (STT) service or API to convert speech to text.
- **“Online”**: Transcripts should be generated in near real time (streaming or short segments) so text appears as the user speaks, not only after they stop.
- **Output**: Text segments (e.g., words or phrases) with optional timing if the API provides it.

### 5. Speech Bubbles on Top of Faces
- **Placement**: For each detected face, show a **speech bubble** positioned **above that person’s head** (e.g., above the face bounding box).
- **Content**: The bubble displays the **current transcript** for that speaker (or the “active” speaker if only one is tracked).
- **Behavior**:
  - Update the bubble text as new transcript text is produced.
  - Keep the bubble anchored to the face as the person moves (update position each frame or at detection rate).
- **Design**: Bubbles should be readable (contrast, font size) and not obscure the face; style can be simple (e.g., rounded rectangle with tail pointing to the head).

## Non-Functional Goals (MVP)
- **Latency**: Minimize delay between speaking and bubble update so it feels “live.”
- **Privacy**: Prefer processing that can run locally where possible; if using a cloud STT, document data handling.
- **Browser/device**: Specify supported browsers (e.g., Chrome for Web Speech API) and any device requirements (camera, microphone).

## Out of Scope for MVP
- Multi-speaker diarization (who said what when multiple people are on camera) can be simplified: e.g., single speaker or “active speaker” only.
- Offline-only operation is not required for MVP; “online” transcripts are the goal.
- No requirement for persistence of transcripts or replay; focus on live overlay only.

## Success Criteria
- Camera feed is visible and face(s) are detected in real time.
- When the user speaks, voice is detected and speech is transcribed.
- Transcript text appears in a bubble above the detected face and updates as the user continues speaking.
