# USER_GUIDE.md — Using SIGNIFY Offline

## 1. Starting the System
Run `./run.sh` in the project root and open `http://localhost:5173` in Chrome or Safari. Verify the header pills show **API HEALTHY** and **VOSK + TTS OFFLINE READY**.

## 2. Sign to Text & Offline Speech (Path A)
1. Optionally select or create your **User Profile** in the **Profiles & Personalization** tab first so confirmations and recognition history are tracked for you.
2. Open **Sign to Text & Speech** and pick a recognition task:
   - **Auto (Isolated → Continuous):** Uses the 113-sign Isolated Classifier when confident, or falls back to Continuous BiLSTM-CTCV2.
   - **Static Alphabet (A–Z):** Recognizes static finger-spelling letters and assembles words letter-by-letter.
   - **Continuous Fingerspelling:** Decodes continuous fingerspelled sequences into words.
   - **Isolated Words (113) / Continuous Sentences (164):** Explicit task modes.
3. Click **Start Camera** and allow webcam access. Hand landmarks render in real time on the video preview.
4. When a prediction is **Uncertain**, an amber confirmation banner appears with top candidates and a manual label input—confirming saves that labeled example to your personal dataset.
5. Edit text in the **Assembled Sentence** box if desired, then click **Speak Offline**, **Replay**, **Stop**, **Copy**, or **Clear**.

## 3. Speech to Sign (Path B)
1. Open **Speech to Sign**.
2. Click **Record Mic**, speak a phrase clearly (e.g., *"bring water for me"* or *"are you free today"*), then click **Stop & Transcribe**.
3. Vosk transcribes your audio offline into the **Vosk Microphone Transcript** card and automatically populates the editable sentence box and searches the verified H.264 sign library.
4. If no speech was detected, an explicit error is shown instead of reusing previously typed text.
5. Supported phrases automatically load and play in the H.264 video player with **Play/Pause** and **Replay** controls. Unsupported phrases display the missing words and clickable closest supported phrases.

## 4. Profiles & Personalization
1. Create an isolated profile with explicit local-storage consent.
2. Collect 3+ confirmed/corrected examples during live signing.
3. Click **Train & Validate Adapter (φ_u)**. If the candidate adapter passes the regression gate, it activates automatically; otherwise the base model remains safe.
4. Use **Rollback** at any time to restore an earlier adapter or `v0` (base model), or **Delete** to purge all local data for a profile.
