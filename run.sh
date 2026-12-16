#!/usr/bin/env bash
set -e

# =============================================================================
# SignBridge AI — Unified Startup Script
# Starts FastAPI backend (port 8000) and Vite frontend (port 5173)
# =============================================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$PROJECT_ROOT/backend"
FRONTEND_DIR="$PROJECT_ROOT/frontend"

echo "============================================================"
echo "  🚀 Starting SIGNIFY (Built on SignBridge AI)"
echo "============================================================"

# --- 1. Find Python environment ---
PYTHON_BIN=""
if [ -f "$BACKEND_DIR/.venv/bin/python" ] && "$BACKEND_DIR/.venv/bin/python" -c "import fastapi, torch, uvicorn" 2>/dev/null; then
    PYTHON_BIN="$BACKEND_DIR/.venv/bin/python"
    echo "✔ Using backend virtual environment: $PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import fastapi, torch, uvicorn" 2>/dev/null; then
    PYTHON_BIN="$(command -v python3)"
    echo "✔ Using system Python: $PYTHON_BIN"
elif [ -f "$BACKEND_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$BACKEND_DIR/.venv/bin/python"
    echo "⚠ Virtual environment exists but is missing packages. Installing dependencies..."
    "$PYTHON_BIN" -m pip install -r "$BACKEND_DIR/requirements.txt"
else
    echo "Creating virtual environment in backend/.venv..."
    python3 -m venv "$BACKEND_DIR/.venv"
    PYTHON_BIN="$BACKEND_DIR/.venv/bin/python"
    "$PYTHON_BIN" -m pip install --upgrade pip
    "$PYTHON_BIN" -m pip install -r "$BACKEND_DIR/requirements.txt"
fi

# --- 2. Check model weights & offline resources ---
MODEL_FILE="$BACKEND_DIR/models/isolated_sign_model_v2.pt"
if [ ! -f "$MODEL_FILE" ]; then
    MODEL_FILE="$BACKEND_DIR/models/isolated_sign_model_v1.pt"
fi
FRAME_MODEL_FILE="$BACKEND_DIR/models/frame_bilstm_ctc_v1.pt"
ALPHA_MODEL_FILE="$BACKEND_DIR/models/alphabet_classifier_v1.pt"
ASR_DIR="$BACKEND_DIR/models/asr/vosk-model-small-en-in-0.4"

if [ -f "$MODEL_FILE" ] || [ -f "$FRAME_MODEL_FILE" ] || [ -f "$ALPHA_MODEL_FILE" ]; then
    echo "✔ SIGNIFY model weights verified in $BACKEND_DIR/models/"
else
    echo "⚠ Model checkpoints missing in $BACKEND_DIR/models/"
    echo "  Run: cd backend && PYTHONPATH=. $PYTHON_BIN -m app.pipeline all"
fi

if [ -d "$ASR_DIR" ]; then
    echo "✔ Offline Vosk ASR model ready: $ASR_DIR"
else
    echo "⚠ Offline Vosk ASR model missing under $BACKEND_DIR/models/asr/"
fi

# --- 3. Clean up stale ports ---
echo "Cleaning up any stale processes on ports 8000 & 5173..."
lsof -ti:8000 | xargs kill -9 2>/dev/null || true
lsof -ti:5173 | xargs kill -9 2>/dev/null || true

# --- 4. Start Backend Server ---
echo "Starting FastAPI backend on http://127.0.0.1:8000..."
cd "$PROJECT_ROOT"
BACKEND_LOG="$PROJECT_ROOT/backend.log"
PYTHONPATH="$BACKEND_DIR" "$PYTHON_BIN" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 > "$BACKEND_LOG" 2>&1 &
BACKEND_PID=$!

# Trap signals for graceful shutdown
cleanup() {
    echo ""
    echo "🛑 Shutting down SignBridge AI services..."
    if [ -n "$FRONTEND_PID" ]; then
        kill "$FRONTEND_PID" 2>/dev/null || true
    fi
    if [ -n "$BACKEND_PID" ]; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
    lsof -ti:8000 | xargs kill -9 2>/dev/null || true
    lsof -ti:5173 | xargs kill -9 2>/dev/null || true
    echo "✔ Shutdown complete."
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# --- 5. Wait for Backend Health Check ---
echo -n "Waiting for backend to become healthy"
MAX_RETRIES=30
COUNT=0
HEALTHY=0
while [ $COUNT -lt $MAX_RETRIES ]; do
    # Check if backend process crashed early
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo ""
        echo "❌ Backend process crashed during startup! Log output:"
        echo "------------------------------------------------------------"
        cat "$BACKEND_LOG"
        echo "------------------------------------------------------------"
        exit 1
    fi

    if curl -s "http://127.0.0.1:8000/health" 2>/dev/null | grep -q "ok" || "$PYTHON_BIN" -c "import urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=1); exit(0 if b'ok' in resp.read() else 1)" 2>/dev/null; then
        HEALTHY=1
        break
    fi
    echo -n "."
    sleep 0.8
    COUNT=$((COUNT + 1))
done
echo ""

if [ $HEALTHY -eq 1 ]; then
    echo "✔ Backend is UP and HEALTHY! (http://127.0.0.1:8000/health)"
else
    echo "❌ Backend health check timed out. Backend log output:"
    echo "------------------------------------------------------------"
    cat "$BACKEND_LOG"
    echo "------------------------------------------------------------"
    exit 1
fi

# --- 6. Start Frontend Development Server ---
echo "Starting Vite frontend dev server..."
cd "$FRONTEND_DIR"

if [ ! -d "node_modules" ]; then
    echo "Installing frontend npm packages..."
    npm install
fi

npm run dev &
FRONTEND_PID=$!

sleep 2

echo "============================================================"
echo "  🎉 SignBridge AI is running!"
echo ""
echo "  👉 Frontend URL : http://localhost:5173"
echo "  👉 Backend API  : http://127.0.0.1:8000"
echo "  👉 API Docs     : http://127.0.0.1:8000/docs"
echo "  👉 Health Check : http://127.0.0.1:8000/health"
echo ""
echo "  Press Ctrl+C to stop both servers."
echo "============================================================"

# Wait for frontend process
wait "$FRONTEND_PID"
