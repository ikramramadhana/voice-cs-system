"""
stt.py — Speech-to-Text via whisper.cpp (subprocess) or openai-whisper (Python).

Priority:
  1. whisper.cpp binary  (faster, CPU-friendly)
  2. openai-whisper Python package  (fallback)

Environment variables (set in .env):
  WHISPER_CPP_BIN   — path to whisper.cpp main binary
                      default: <project>/models/whisper.cpp/build/bin/whisper-cli
  WHISPER_MODEL     — path to .gguf model file
                      default: <project>/models/whisper.cpp/models/ggml-large-v3-turbo.bin
  WHISPER_LANG      — language hint, e.g. "id" or leave empty for auto-detect
"""

import os
import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from app.utils import project_path, logger

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
WHISPER_CPP_BIN: Path = Path(
    os.getenv(
        "WHISPER_CPP_BIN",
        str(project_path("models", "whisper.cpp", "build", "bin", "whisper-cli")),
    )
)
WHISPER_MODEL: Path = Path(
    os.getenv(
        "WHISPER_MODEL",
        str(project_path("models", "whisper.cpp", "models", "ggml-large-v3-turbo.bin")),
    )
)
WHISPER_LANG: str = os.getenv("WHISPER_LANG", "")   # empty = auto

_stt_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# whisper.cpp backend
# ---------------------------------------------------------------------------

def _transcribe_whisper_cpp(audio_path: Path) -> dict:
    """
    Run whisper.cpp binary and return {"text": str, "language": str, "backend": "whisper.cpp"}.
    """
    if not WHISPER_CPP_BIN.exists():
        raise FileNotFoundError(
            f"whisper.cpp binary not found at {WHISPER_CPP_BIN}. "
            "Build it first: cmake -B build && cmake --build build --config Release"
        )
    if not WHISPER_MODEL.exists():
        raise FileNotFoundError(
            f"Whisper model not found at {WHISPER_MODEL}. "
            "Download with: ./models/download-ggml-model.sh large-v3-turbo"
        )

    cmd = [
        str(WHISPER_CPP_BIN),
        "-m", str(WHISPER_MODEL),
        "-f", str(audio_path),
        "--output-json",
        "--no-timestamps",
    ]
    if WHISPER_LANG:
        cmd += ["-l", WHISPER_LANG]

    _stt_logger.info("Running whisper.cpp: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if result.returncode != 0:
        raise RuntimeError(f"whisper.cpp failed:\n{result.stderr}")

    # whisper.cpp with --output-json writes <audio>.json alongside the input file
    json_path = audio_path.with_suffix(".json")
    if json_path.exists():
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        text = " ".join(seg.get("text", "") for seg in data.get("transcription", []))
        language = data.get("result", {}).get("language", "unknown")
        json_path.unlink(missing_ok=True)
    else:
        # fallback: parse stdout
        text = result.stdout.strip()
        language = "unknown"

    return {"text": text.strip(), "language": language, "backend": "whisper.cpp"}


# ---------------------------------------------------------------------------
# openai-whisper Python fallback
# ---------------------------------------------------------------------------

def _transcribe_openai_whisper(audio_path: Path) -> dict:
    """Fallback using the openai-whisper Python package."""
    try:
        import whisper  # type: ignore
    except ImportError:
        raise ImportError(
            "openai-whisper is not installed and whisper.cpp binary not found. "
            "Install with: pip install openai-whisper"
        )

    model_name = os.getenv("WHISPER_PY_MODEL", "large-v3")
    _stt_logger.info("Loading openai-whisper model '%s'…", model_name)
    download_root = os.getenv("WHISPER_DOWNLOAD_ROOT", None)
    model = whisper.load_model(model_name, download_root=download_root) 

    options: dict = {}
    if WHISPER_LANG:
        options["language"] = WHISPER_LANG

    _stt_logger.info("Transcribing %s with openai-whisper…", audio_path)
    result = model.transcribe(str(audio_path), **options)

    return {
        "text": result["text"].strip(),
        "language": result.get("language", "unknown"),
        "backend": "openai-whisper",
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def transcribe(audio_path: Path) -> dict:
    """
    Transcribe *audio_path* and return:
    {
        "text":     str,      # raw transcript
        "language": str,      # detected language code
        "backend":  str,      # which backend was used
    }
    Tries whisper.cpp first, falls back to openai-whisper.
    """
    _stt_logger.info("Starting transcription for %s", audio_path)

    try:
        result = _transcribe_whisper_cpp(audio_path)
    except (FileNotFoundError, RuntimeError) as exc:
        _stt_logger.warning(
            "whisper.cpp unavailable (%s). Falling back to openai-whisper.", exc
        )
        result = _transcribe_openai_whisper(audio_path)

    _stt_logger.info(
        "Transcription done [%s] lang=%s: %r",
        result["backend"],
        result["language"],
        result["text"][:80],
    )
    return result
