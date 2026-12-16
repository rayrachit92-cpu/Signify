# INSTALLATION_GUIDE.md — SIGNIFY Setup & Commands (macOS / Linux / Windows)

## Prerequisites
- **macOS Apple Silicon (ARM64) / Linux / Windows 10+**
- **Python 3.11** (verified on macOS `3.11.15 arm64`)
- **Node.js 18+** and `npm`

## 1. Backend Setup
### macOS / Linux
```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows PowerShell
```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Offline Vosk Indian-English ASR Model (Apache-2.0)
Ensure `backend/models/asr/vosk-model-small-en-in-0.4/` is extracted (already installed in this workspace). If setting up on a fresh machine:
```bash
mkdir -p backend/models/asr
curl -L -o backend/models/asr/vosk-model-small-en-in-0.4.zip https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip
unzip backend/models/asr/vosk-model-small-en-in-0.4.zip -d backend/models/asr/
```

## 3. Frontend Setup
```bash
cd frontend
npm install
npm run build
```

## 4. Pipeline Commands (`backend/app/pipeline.py`)
Run from project root (macOS/Linux):
```bash
PYTHONPATH=backend backend/.venv/bin/python -m app.pipeline download
PYTHONPATH=backend backend/.venv/bin/python -m app.pipeline inspect
PYTHONPATH=backend backend/.venv/bin/python -m app.pipeline preprocess --task all
PYTHONPATH=backend backend/.venv/bin/python -m app.pipeline train --task all
PYTHONPATH=backend backend/.venv/bin/python -m app.pipeline evaluate
# Or run full pipeline:
PYTHONPATH=backend backend/.venv/bin/python -m app.pipeline all
```

Windows PowerShell:
```powershell
$env:PYTHONPATH="backend"
backend\.venv\Scripts\python.exe -m app.pipeline download
backend\.venv\Scripts\python.exe -m app.pipeline inspect
backend\.venv\Scripts\python.exe -m app.pipeline preprocess --task all
backend\.venv\Scripts\python.exe -m app.pipeline train --task all
backend\.venv\Scripts\python.exe -m app.pipeline evaluate
```

## 5. Run Complete Application
```bash
./run.sh
```
- **Frontend URL:** `http://localhost:5173`
- **Backend API:** `http://127.0.0.1:8000`
- **Interactive Docs:** `http://127.0.0.1:8000/docs`
