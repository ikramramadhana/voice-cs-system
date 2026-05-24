"""
main.py — FastAPI backend for the Code-Switching Speech-to-Speech system.

Endpoints:
  POST /voice-chat          — full STT → LLM → TTS pipeline
  POST /transcribe          — STT only
  GET  /health              — health check
  GET  /logs                — retrieve pipeline log entries
"""

import os
import json
import shutil
import logging
import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from dotenv import load_dotenv

load_dotenv()

from app.utils import (
    normalize_text,
    tag_code_switching,
    detect_dominant_language,
    temp_audio_path,
    cleanup_temp_file,
    project_path,
    ensure_dir,
    logger,
)
from app.stt import transcribe
from app.llm import generate_response, ModeType
from app.tts import synthesise

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Code-Switching Speech-to-Speech API",
    description="Multilingual (ID/EN/AR) STT → LLM → TTS pipeline — NLP Praktikum UAS 2025/2026",
    version="1.0.0",
)

# Log storage
LOG_DIR: Path = project_path("log")
ensure_dir(LOG_DIR)
PIPELINE_LOG_FILE: Path = LOG_DIR / "pipeline_log.jsonl"

_api_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_log_entry(entry: dict) -> None:
    """Append a JSON log entry to the pipeline log file."""
    entry["timestamp"] = datetime.datetime.utcnow().isoformat()
    with open(PIPELINE_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "service": "voice-cs-system"}


@app.get("/logs")
def get_logs(limit: int = 50):
    """Return the last *limit* pipeline log entries."""
    if not PIPELINE_LOG_FILE.exists():
        return {"entries": []}
    entries = []
    with open(PIPELINE_LOG_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return {"entries": entries[-limit:]}


@app.post("/transcribe")
async def transcribe_only(audio: UploadFile = File(...)):
    """
    STT-only endpoint.
    Upload an audio file; receive transcript + language tag.
    """
    tmp_path = temp_audio_path(audio.filename or "upload.wav")
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)

        stt_result = transcribe(tmp_path)
        tagged = tag_code_switching(stt_result["text"])
        normalized = normalize_text(stt_result["text"])

        return {
            "transcript":  stt_result["text"],
            "normalized":  normalized,
            "language":    stt_result["language"],
            "tagged":      tagged,
            "dominant_lang": detect_dominant_language(stt_result["text"]),
            "backend":     stt_result["backend"],
        }
    except Exception as exc:
        _api_logger.exception("Transcription error")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        cleanup_temp_file(tmp_path)


@app.post("/voice-chat")
async def voice_chat(
    audio: UploadFile = File(...),
    mode: str = Form("preserve"),
    use_tagging: bool = Form(False),
):
    """
    Full pipeline: STT → (normalise/tag) → LLM → TTS.

    Parameters
    ----------
    audio       : uploaded audio file (.wav recommended)
    mode        : "preserve" | "normalized" | "translate"
    use_tagging : whether to pass language-tagged tokens to the LLM prompt
    """
    if mode not in ("preserve", "normalized", "translate"):
        raise HTTPException(
            status_code=400,
            detail="mode must be one of: preserve, normalized, translate",
        )

    tmp_path = temp_audio_path(audio.filename or "upload.wav")
    log_entry: dict = {"filename": audio.filename, "mode": mode}

    try:
        # ── 1. Save upload ────────────────────────────────────────────────
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)

        # ── 2. STT ────────────────────────────────────────────────────────
        stt_result = transcribe(tmp_path)
        raw_text = stt_result["text"]
        log_entry["stt"] = stt_result
        _api_logger.info("[STT] %r", raw_text)

        # ── 3. Text processing ────────────────────────────────────────────
        normalized = normalize_text(raw_text)
        tagged = tag_code_switching(raw_text) if use_tagging else None
        dominant_lang = detect_dominant_language(raw_text)
        log_entry["normalized"] = normalized
        log_entry["dominant_lang"] = dominant_lang

        # Choose text to send to LLM
        llm_input = normalized if mode == "normalized" else raw_text

        # ── 4. LLM ────────────────────────────────────────────────────────
        llm_result = generate_response(
            transcript=llm_input,
            mode=mode,           # type: ignore[arg-type]
            tagged_tokens=tagged,
        )
        response_text = llm_result["response_text"]
        log_entry["llm"] = llm_result
        _api_logger.info("[LLM] %r", response_text[:120])

        # ── 5. TTS ────────────────────────────────────────────────────────
        tts_output_path = synthesise(response_text, per_language=True)
        log_entry["tts_output"] = str(tts_output_path)
        _api_logger.info("[TTS] saved to %s", tts_output_path)

        # ── 6. Log & return ───────────────────────────────────────────────
        log_entry["status"] = "success"
        _save_log_entry(log_entry)

        return FileResponse(
            path=str(tts_output_path),
            media_type="audio/wav",
            filename=tts_output_path.name,
            headers={
                "X-Transcript":    raw_text.encode('ascii', 'ignore').decode('ascii').replace('\n', ' ').replace('\r', ''),
                "X-Normalized":    normalized.encode('ascii', 'ignore').decode('ascii').replace('\n', ' ').replace('\r', ''),
                "X-LLM-Response":  response_text[:200].encode('ascii', 'ignore').decode('ascii').replace('\n', ' ').replace('\r', ''),
                "X-Dominant-Lang": str(dominant_lang).encode('ascii', 'ignore').decode('ascii'),
                "X-Mode":          str(mode).encode('ascii', 'ignore').decode('ascii'),
            },
        )

    except Exception as exc:
        log_entry["status"] = "error"
        log_entry["error"] = str(exc)
        _save_log_entry(log_entry)
        _api_logger.exception("Pipeline error")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        cleanup_temp_file(tmp_path)
