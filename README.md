# SignBridge AI — Real-Time Continuous Indian Sign Language to Text & Voice Conversion System

SignBridge AI is a fully automatic, real-time Indian Sign Language (ISL) recognition system. It continuously captures hand gestures from your webcam, tracks 3D skeletal landmarks via local MediaPipe Tasks Vision (WASM), and decodes them into text and speech using a Bidirectional LSTM with Connectionist Temporal Classification (BiLSTM-CTC).

---

## Key Features

1. **Automatic Continuous Recognition (No Capture Button)**:
   - Starts recognition automatically upon camera start.
   - Uses a rolling temporal window (~30 frames at 12–15 FPS) with temporal deduplication.
   - Pause and Resume recognition controls without stopping the video feed.
2. **Motion-Aware & Confidence-Filtered**:
   - Stationary or resting hands are automatically detected and filtered (`motion_detected: false`).
   - Low-confidence noise is filtered (`min_confidence: 0.22`), preventing false token hallucinations.
3. **Live Sentence Accumulation & Gloss Mapping**:
   - Recognized glosses accumulate into complete sentences in real time.
   - Known ISL gloss phrases (e.g. `BRING WATER ME`, `YOU FREE TODAY`) map to natural English sentences.
4. **Fast Text-to-Speech Output**:
   - Speaks recognized words and sentences using browser `speechSynthesis` (preferring Indian English `en-IN`).
   - Mute/Unmute audio toggle, Stop audio, and Repeat speech controls.
5. **Ultra-Low Latency**:
   - Local PyTorch inference runs in ~5–15ms per chunk on CPU.

---

## System Architecture

```
Webcam Video (640×480)
       │
       ▼
Local MediaPipe Tasks Vision (Runs in Browser via WASM)
       │  Extracts 126 relative 3D landmark features (2 hands × 21 landmarks × X/Y/Z)
       ▼
Rolling Temporal Window (~30 frames, ~12 FPS)
       │  Motion check: filters out resting/inactive hands
       ▼  HTTP POST /predict-sequence (every ~850ms)
FastAPI Backend (PyTorch BiLSTM-CTC)
       │  Continuous sequence classification via CTC
       ▼
Greedy CTC Decoder + Softmax Confidence Filtering
       │  Rejects outputs below confidence threshold (>= 0.22)
       ▼
Continuous Live Translation UI (Dark + Mint Green Theme)
       │
       ├── Live Accumulated Sentence Display
       ├── Latest Recognized Sign Spotlight Card
       ├── Confidence Progress Bar & Inference Latency
       ├── Natural English Meaning Output
       └── Browser Web Speech API Voice Synthesis (Indian English `en-IN`)
```

---

## Quickstart Instructions

### 1. Start the Backend API

From the project root:

```bash
# Start FastAPI backend server on port 8000
PYTHONPATH=backend uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- API Base URL: `http://127.0.0.1:8000`
- Interactive API Docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 2. Start the Frontend Application

In a separate terminal window:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in Google Chrome and click **Start Camera** to begin continuous translation!

---

## Model Training & Evaluation

```bash
# Train the BiLSTM-CTC model for 100 epochs with Cosine Annealing LR
PYTHONPATH=backend python3 -m app.train --epochs 100 --batch-size 16 --lr 2e-3 --patience 30

# Run evaluation on held-out test split
PYTHONPATH=backend python3 -m app.evaluate

# Plot and save loss curves to models/training_loss.png
PYTHONPATH=backend python3 -m app.plot_training
```

---

## API Endpoints Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server health and model readiness status |
| `GET` | `/api/model-info` | Returns model architecture, vocab size, and training history |
| `GET` | `/api/vocabulary` | Returns list of all 167 supported ISL gloss tokens |
| `POST` | `/predict-sequence` | Continuous sequence inference with motion & confidence filtering |
| `POST` | `/api/predict` | Sequence prediction endpoint alias |
| `POST` | `/api/recognize` | Continuous recognition endpoint alias |
| `POST` | `/api/reset` | Resets cached model state |
