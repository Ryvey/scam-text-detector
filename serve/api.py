"""Single-worker hosted prediction service. Run with Uvicorn access logs off."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from .assets import DEFAULT, prepare
from .runtime import BUNDLES, NAMES, predict

SITE = "https://ryvey.github.io"
HOME = SITE + "/scam-text-detector/"
FOLDER = Path(os.getenv("SCAMSCOPE_ASSETS", str(DEFAULT)))
LIMIT = 8192
recent = deque()
busy = asyncio.Lock()


@asynccontextmanager
async def start(app):
    prepare(FOLDER)
    for suffix in BUNDLES:
        predict("See you at lunch.", suffix, FOLDER)
    yield


app = FastAPI(lifespan=start, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=[SITE], allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"], max_age=600)


def response(body, code=200):
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if code == 429:
        headers["Retry-After"] = "5"
    return JSONResponse(body, status_code=code, headers=headers)


@app.get("/")
async def home():
    return RedirectResponse(HOME)


@app.get("/api/status")
async def status():
    return response({k: NAMES for k in BUNDLES})


@app.post("/api/analyze")
async def analyze(request: Request):
    # No validation echoes, message logs, persistent message cache, or outbound requests.
    if request.headers.get("origin") not in (None, SITE):
        return response({"error": "Unsupported origin"}, 403)
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        return response({"error": "JSON required"}, 415)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > LIMIT:
            return response({"error": "Body too large"}, 413)
        raw.extend(chunk)
    try:
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict) or set(body) - {"text", "suffix"}:
            raise ValueError
        text = body.get("text")
        suffix = body.get("suffix", "_updated_synth")
        if not isinstance(text, str) or not isinstance(suffix, str) or suffix not in BUNDLES:
            raise ValueError
        if not text.strip() or len(text) > 600 or len(text.split()) > 80:
            raise ValueError
        text.encode("utf-8")
    except (ValueError, RecursionError):
        return response({"error": "Use 1–600 characters and at most 80 words."}, 400)
    now = time.monotonic()
    while recent and now - recent[0] >= 60:
        recent.popleft()
    if busy.locked() or len(recent) >= 30:
        return response({"error": "Busy. Try again shortly."}, 429)
    async with busy:
        recent.append(now)
        try:
            result = await asyncio.to_thread(predict, text.strip(), suffix, FOLDER)
        except Exception:
            return response({"error": "Prediction unavailable"}, 503)
    return response(result)
