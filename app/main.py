"""Epsilon — starfield plate solver web app.

Run with:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import io
import os

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.solver import PlateSolver, DB_PATH

WEB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'web'))

MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_DIMENSION = 4096  # downscale larger images before solving

app = FastAPI(title='Epsilon Plate Solver')
solver: PlateSolver | None = None


@app.on_event('startup')
def _load_solver():
    global solver
    if not os.path.exists(DB_PATH):
        raise RuntimeError(
            f'Pattern database not found at {DB_PATH}. '
            'Run scripts/build_database.py first (see README).')
    solver = PlateSolver()


@app.post('/api/solve')
async def solve(image: UploadFile = File(...),
                fov_estimate: float | None = Form(None),
                fov_max_error: float | None = Form(None)):
    raw = await image.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({'solved': False, 'error': 'Image too large (max 32 MB).'},
                            status_code=413)
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        return JSONResponse({'solved': False, 'error': 'Could not decode image.'},
                            status_code=400)

    scale = 1.0
    if max(img.size) > MAX_DIMENSION:
        scale = MAX_DIMENSION / max(img.size)
        img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)))

    try:
        result = solver.solve(img, fov_estimate=fov_estimate,
                              fov_max_error=fov_max_error)
    except Exception as e:  # solver failure should not 500 silently
        return JSONResponse({'solved': False, 'error': f'Solver error: {e}'},
                            status_code=500)
    result['scale'] = scale  # frontend maps solver pixels back to original
    return JSONResponse(result)


@app.get('/api/health')
def health():
    return {'status': 'ok', 'database_loaded': solver is not None}


@app.get('/')
def index():
    return FileResponse(os.path.join(WEB_DIR, 'index.html'))


app.mount('/', StaticFiles(directory=WEB_DIR), name='static')
