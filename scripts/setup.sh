#!/usr/bin/env bash
# One-shot setup: install dependencies. The pattern database and catalogs are
# committed to the repository, so no downloads are needed to run the app.
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -r requirements.txt
# cedar-solve declares numpy<2 / Pillow<9 upper bounds that are unnecessary
# for our usage; install without deps to keep modern numpy/Pillow.
pip install --no-deps cedar-solve==0.5.1

echo
echo "Setup complete. Start the app with:"
echo "  uvicorn app.main:app --host 0.0.0.0 --port 8000"
