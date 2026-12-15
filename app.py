"""Run the loopback-only dashboard with uv run python app.py."""
import argparse
from pathlib import Path
import threading
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from scam_detector.inference import VARIANTS, analyze, available

ROOT = Path(__file__).resolve().parent
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
lock = threading.Lock()


@app.get("/")
def index():
    return FileResponse(ROOT / "ScamScope.html", headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def status():
    return {key: available(key) for key in VARIANTS}


class Message(BaseModel):
    text: str = Field(max_length=600)
    suffix: str = "_updated_synth"


@app.post("/api/analyze")
def analyze_message(message: Message, request: Request):
    if request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
        raise HTTPException(403, "Open the dashboard on this computer.")
    with lock:
        try:
            return analyze(message.text, message.suffix)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7874)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.open:
        threading.Timer(1.6, webbrowser.open, args=(f"http://127.0.0.1:{args.port}/",)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
