"""
tts.py — Text-to-Speech via Coqui TTS (local model).

Environment variables (set in .env):
  TTS_MODEL_PATH   — path to tts_models config JSON  (optional; uses auto-download)
  TTS_CONFIG_PATH  — path to config.json
  TTS_SPEAKERS_PATH— path to speakers.pth
  TTS_MODEL_NAME   — Coqui model name for auto-download (default: tts_models/id/cv/vits)
  TTS_OUTPUT_DIR   — where synthesised .wav files are saved
"""

import os
import logging
import uuid
from pathlib import Path

from app.utils import project_path, ensure_dir, split_by_language

_tts_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TTS_MODEL_NAME: str = os.getenv(
    "TTS_MODEL_NAME", "tts_models/en/ljspeech/tacotron2-DDC"
)
TTS_MODEL_PATH: str = os.getenv("TTS_MODEL_PATH", "")
TTS_CONFIG_PATH: str = os.getenv("TTS_CONFIG_PATH", "")
TTS_SPEAKERS_PATH: str = os.getenv("TTS_SPEAKERS_PATH", "")
TTS_OUTPUT_DIR: Path = Path(
    os.getenv("TTS_OUTPUT_DIR", str(project_path("data", "tts_output")))
)
ensure_dir(TTS_OUTPUT_DIR)

# Fallback English TTS model when Indonesian is unavailable
_EN_MODEL = "tts_models/en/ljspeech/vits"
_AR_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"

# ---------------------------------------------------------------------------
# Lazy-loaded TTS instances
# ---------------------------------------------------------------------------
_tts_instances: dict[str, object] = {}


def _get_tts(lang: str = "id"):
    """Return (and cache) a TTS instance for the given language."""
    if lang in _tts_instances:
        return _tts_instances[lang]

    try:
        from TTS.api import TTS  # type: ignore
    except ImportError:
        raise ImportError(
            "Coqui TTS is not installed. Run: pip install coqui-tts"
        )

    model_name: str
    use_gpu = False  # keep CPU-safe; set True if GPU available

    if lang == "id":
        if TTS_MODEL_PATH and TTS_CONFIG_PATH:
            _tts_logger.info("Loading local Coqui TTS model from %s", TTS_MODEL_PATH)
            tts = TTS(
                model_path=TTS_MODEL_PATH,
                config_path=TTS_CONFIG_PATH,
            ).to("cpu")
        else:
            _tts_logger.info("Auto-downloading Coqui TTS model: %s", TTS_MODEL_NAME)
            tts = TTS(TTS_MODEL_NAME, gpu=use_gpu)
    elif lang == "en":
        tts = TTS(_EN_MODEL, gpu=use_gpu)
    else:
        # AR and other: use multilingual XTTS or fall back to EN
        try:
            tts = TTS(_AR_MODEL, gpu=use_gpu)
        except Exception:
            _tts_logger.warning("AR model unavailable, using EN fallback for lang=%s", lang)
            tts = TTS(_EN_MODEL, gpu=use_gpu)

    _tts_instances[lang] = tts
    return tts


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def synthesise(text: str, per_language: bool = True) -> Path:
    """
    Synthesise *text* to speech and save as a .wav file.

    Parameters
    ----------
    text         : response text (may contain mixed languages)
    per_language : if True, split text by language segment and concatenate

    Returns
    -------
    Path to the generated .wav file.
    """
    output_path = TTS_OUTPUT_DIR / f"tts_{uuid.uuid4().hex[:8]}.wav"

    if per_language:
        segments = split_by_language(text)
        _tts_logger.info("TTS segments: %s", segments)

        # Synthesise each segment separately, then concatenate
        segment_paths: list[Path] = []
        for i, seg in enumerate(segments):
            seg_lang = seg["lang"].lower()
            if seg_lang == "ar":
                tts_lang = "ar"
            elif seg_lang == "en":
                tts_lang = "en"
            else:
                tts_lang = "id"

            seg_path = TTS_OUTPUT_DIR / f"seg_{uuid.uuid4().hex[:6]}_{i}.wav"
            try:
                tts = _get_tts(tts_lang)
                tts.tts_to_file(text=seg["text"], file_path=str(seg_path))
                segment_paths.append(seg_path)
                _tts_logger.debug("Segment %d synthesised: %s", i, seg_path)
            except Exception as exc:
                _tts_logger.warning("TTS failed for segment %d (%s): %s", i, seg_lang, exc)
                # Try ID as last resort
                try:
                    tts = _get_tts("id")
                    tts.tts_to_file(text=seg["text"], file_path=str(seg_path))
                    segment_paths.append(seg_path)
                except Exception as exc2:
                    _tts_logger.error("All TTS fallbacks failed for segment %d: %s", i, exc2)

        if len(segment_paths) == 1:
            segment_paths[0].rename(output_path)
        elif len(segment_paths) > 1:
            _concatenate_wav(segment_paths, output_path)
            for p in segment_paths:
                p.unlink(missing_ok=True)
        else:
            raise RuntimeError("TTS produced no audio segments.")
    else:
        # Single-pass synthesis with default (ID) model
        tts = _get_tts("id")
        tts.tts_to_file(text=text, file_path=str(output_path))

    _tts_logger.info("TTS output saved to %s", output_path)
    return output_path


def _concatenate_wav(paths: list[Path], output: Path) -> None:
    """Concatenate multiple .wav files into one using soundfile + numpy."""
    try:
        import soundfile as sf  # type: ignore
        import numpy as np

        arrays = []
        sample_rate = None
        for p in paths:
            data, sr = sf.read(str(p))
            sample_rate = sr
            arrays.append(data)

        combined = np.concatenate(arrays, axis=0)
        sf.write(str(output), combined, sample_rate)
        _tts_logger.debug("Concatenated %d segments into %s", len(paths), output)
    except Exception as exc:
        _tts_logger.error("WAV concatenation failed: %s", exc)
        # fallback: just copy the first segment
        import shutil
        shutil.copy(str(paths[0]), str(output))
