"""
llm.py — LLM layer via Google Gemini API (google-genai SDK).

Environment variables (set in .env):
  GEMINI_API_KEY   — your Google AI Studio key (required)
  GEMINI_MODEL     — model name, default: gemini-2.0-flash
"""

import os
import time
import logging
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

_llm_logger = logging.getLogger(__name__)

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Rate-limit safety: sleep between calls when RPM is tight
RPM_SLEEP: float = float(os.getenv("RPM_SLEEP", "2.0"))

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_SYSTEM_PRESERVE = (
    "Kamu adalah asisten yang fasih berbahasa Indonesia, Inggris, dan Arab. "
    "Pengguna berbicara dengan code-switching antara ketiga bahasa tersebut. "
    "Jawablah dalam bahasa yang SAMA dengan pertanyaan, pertahankan pola "
    "code-switching yang ada. Jangan terjemahkan; gunakan campuran kata yang natural. "
    "Berikan jawaban yang membantu, ringkas, dan relevan."
)

_SYSTEM_NORMALIZED = (
    "Kamu adalah asisten berbahasa Indonesia. "
    "Meski input mungkin mengandung kata bahasa Inggris atau Arab, "
    "JAWABLAH SELURUHNYA dalam Bahasa Indonesia yang baik dan benar. "
    "Berikan jawaban yang membantu, ringkas, dan relevan."
)

_SYSTEM_TRANSLATE = (
    "You are a helpful assistant. The user speaks a mix of Indonesian, English, "
    "and Arabic. Respond ENTIRELY in English, translating and answering all content. "
    "Keep the response concise and relevant."
)

ModeType = Literal["preserve", "normalized", "translate"]


# ---------------------------------------------------------------------------
# Gemini client (lazy init)
# ---------------------------------------------------------------------------

_client = None


def _get_client():
    global _client
    if _client is None:
        try:
            from google import genai  # type: ignore
            if not GEMINI_API_KEY:
                raise ValueError(
                    "GEMINI_API_KEY is not set. Add it to your .env file."
                )
            _client = genai.Client(api_key=GEMINI_API_KEY)
            _llm_logger.info("Gemini client initialised (model: %s)", GEMINI_MODEL)
        except ImportError:
            raise ImportError(
                "google-genai is not installed. "
                "Run: pip install -U google-genai"
            )
    return _client


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_response(
    transcript: str,
    mode: ModeType = "preserve",
    tagged_tokens: list[dict] | None = None,
    retries: int = 3,
) -> dict:
    """
    Send *transcript* to Gemini and return:
    {
        "response_text": str,
        "mode":          str,
        "model":         str,
    }
    """
    client = _get_client()

    system_map: dict[ModeType, str] = {
        "preserve":   _SYSTEM_PRESERVE,
        "normalized": _SYSTEM_NORMALIZED,
        "translate":  _SYSTEM_TRANSLATE,
    }
    system_prompt = system_map.get(mode, _SYSTEM_PRESERVE)

    # Build user message
    user_message = transcript
    if tagged_tokens:
        tag_summary = " ".join(f"{t['token']}[{t['lang']}]" for t in tagged_tokens)
        user_message = f"[Tagged input]: {tag_summary}\n\n[Original]: {transcript}"

    _llm_logger.info(
        "Sending to Gemini [mode=%s, model=%s]: %r...",
        mode, GEMINI_MODEL, transcript[:80],
    )

    from google.genai import types  # type: ignore

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                ),
            )
            response_text = response.text.strip()
            _llm_logger.info("Gemini response: %r...", response_text[:80])
            time.sleep(RPM_SLEEP)
            return {
                "response_text": response_text,
                "mode": mode,
                "model": GEMINI_MODEL,
            }
        except Exception as exc:
            last_exc = exc
            _llm_logger.warning(
                "Gemini attempt %d/%d failed: %s", attempt, retries, exc
            )
            if attempt < retries:
                sleep_time = RPM_SLEEP * (2 ** attempt)
                _llm_logger.info("Sleeping %.1f s before retry...", sleep_time)
                time.sleep(sleep_time)

    raise RuntimeError(
        f"Gemini API failed after {retries} attempts. Last error: {last_exc}"
    )