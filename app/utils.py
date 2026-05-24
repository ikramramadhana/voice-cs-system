"""
utils.py — Shared utilities: language detection, text normalization,
code-switching tagging, and audio helpers.
"""

import os
import re
import logging
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Language Detection & Code-Switching Tagging
# ---------------------------------------------------------------------------

# Simple keyword/pattern-based tagger for ID / EN / AR code-switching.
# For production, swap with a proper CLD3 or fastText model.

_AR_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F]+")
_ID_KEYWORDS = {
    "aku", "saya", "kamu", "bisa", "mau", "untuk", "dari", "yang", "dan",
    "ke", "di", "ini", "itu", "dengan", "atau", "ada", "tidak", "akan",
    "sudah", "tolong", "jelaskan", "bagaimana", "kenapa", "apa", "cara",
    "besok", "minggu", "pagi", "buat",
}
_EN_KEYWORDS = {
    "i", "you", "the", "a", "an", "is", "are", "was", "were", "book",
    "flight", "help", "can", "how", "what", "why", "step", "guide",
    "explain", "translate", "schedule", "include", "arrange", "apply",
    "prepare", "translate", "transport", "tips", "feel", "overwhelmed",
}


def detect_language_segment(token: str) -> str:
    """Return 'AR', 'ID', or 'EN' for a single token."""
    if _AR_PATTERN.fullmatch(token.strip()):
        return "AR"
    lower = token.lower().strip(".,?!")
    if lower in _ID_KEYWORDS:
        return "ID"
    if lower in _EN_KEYWORDS:
        return "EN"
    # Fallback heuristic: short common words lean ID
    return "ID"


def tag_code_switching(text: str) -> list[dict]:
    """
    Tokenise *text* and return a list of
    {"token": str, "lang": "AR"|"ID"|"EN"} dicts.
    """
    tokens = text.split()
    tagged = [{"token": t, "lang": detect_language_segment(t)} for t in tokens]
    return tagged


def detect_dominant_language(text: str) -> str:
    """Return the dominant language label for a whole utterance."""
    tags = tag_code_switching(text)
    counts: dict[str, int] = {"ID": 0, "EN": 0, "AR": 0}
    for t in tags:
        counts[t["lang"]] += 1
    return max(counts, key=lambda k: counts[k])


def normalize_text(text: str) -> str:
    """
    Light normalization:
    - collapse whitespace
    - strip leading/trailing spaces
    - lowercase non-Arabic characters
    """
    # preserve Arabic script, lowercase the rest
    result = []
    for char in text:
        if _AR_PATTERN.match(char):
            result.append(char)
        else:
            result.append(char.lower())
    normalized = re.sub(r"\s+", " ", "".join(result)).strip()
    logger.debug("normalize_text: %r → %r", text, normalized)
    return normalized


def split_by_language(text: str) -> list[dict]:
    """
    Group consecutive same-language tokens into segments.
    Returns list of {"lang": str, "text": str}.
    Used by TTS to synthesise per-language chunk.
    """
    tagged = tag_code_switching(text)
    if not tagged:
        return []

    segments: list[dict] = []
    current_lang = tagged[0]["lang"]
    current_tokens: list[str] = [tagged[0]["token"]]

    for item in tagged[1:]:
        if item["lang"] == current_lang:
            current_tokens.append(item["token"])
        else:
            segments.append({"lang": current_lang, "text": " ".join(current_tokens)})
            current_lang = item["lang"]
            current_tokens = [item["token"]]

    segments.append({"lang": current_lang, "text": " ".join(current_tokens)})
    return segments


# ---------------------------------------------------------------------------
# File / Path helpers
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent


def project_path(*parts: str) -> Path:
    """Return an absolute path relative to the project root."""
    return BASE_DIR.joinpath(*parts)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def temp_audio_path(filename: str) -> Path:
    """Return a path inside <project>/data/temp/ for uploaded audio."""
    tmp = project_path("data", "temp")
    ensure_dir(tmp)
    return tmp / filename


def cleanup_temp_file(path: Path) -> None:
    """Delete a temporary file if it exists."""
    try:
        if path.exists():
            path.unlink()
            logger.debug("Cleaned up temp file: %s", path)
    except OSError as exc:
        logger.warning("Could not delete %s: %s", path, exc)
