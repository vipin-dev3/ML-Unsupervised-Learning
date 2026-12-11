#!/usr/bin/env bash
# ==============================================================================
# Unsupervised Learning Studio - Launch Script
# Module 05: Unsupervised Learning (Clustering & PCA)
# Port: 8175
# ==============================================================================

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

PORT=8175
PYTHON_BIN="/home/hemanth/jupyterenv/bin/python"

if [ ! -f "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

echo "======================================================================"
echo " Starting Unsupervised Learning Studio (Module 05: Clustering & PCA)"
echo " Environment: $PYTHON_BIN"
echo " Host: 0.0.0.0 | Port: $PORT"
echo "======================================================================"

# Free port if already occupied
EXISTING_PID=$(lsof -ti :$PORT || true)
if [ -n "$EXISTING_PID" ]; then
    echo "[!] Port $PORT is occupied by PID $EXISTING_PID. Terminating..."
    kill -9 $EXISTING_PID 2>/dev/null || true
    sleep 1
fi

# Launch FastAPI server
exec "$PYTHON_BIN" -m uvicorn app:app --host 0.0.0.0 --port $PORT
