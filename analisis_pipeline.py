"""
analisis_pipeline.py — Batch pipeline analysis for the full code-switching corpus.

Usage:
    python analisis_pipeline.py \
        --audio-dir  data/corpus/audio \
        --output-dir data/manifests \
        --mode       preserve \
        --limit      50

The script:
  1. Discovers all .wav files in --audio-dir
  2. Runs STT on each
  3. Runs LLM in the requested mode
  4. Runs TTS
  5. Computes WER/CER against reference transcripts (if available)
  6. Saves a full results JSON + a summary CSV
"""

import os
import csv
import json
import time
import shutil
import logging
import argparse
from pathlib import Path
from typing import Optional

# Ensure project root is importable
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

from app.stt import transcribe
from app.llm import generate_response
from app.tts import synthesise
from app.utils import (
    normalize_text,
    tag_code_switching,
    detect_dominant_language,
    ensure_dir,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# WER / CER utilities
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _char_tokenize(text: str) -> list[str]:
    return list(text.lower().replace(" ", ""))


def _edit_distance(a: list, b: list) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[j] = prev[j - 1]
            else:
                dp[j] = 1 + min(prev[j], dp[j - 1], prev[j - 1])
    return dp[n]


def wer(reference: str, hypothesis: str) -> float:
    r, h = _tokenize(reference), _tokenize(hypothesis)
    if not r:
        return 0.0
    return _edit_distance(r, h) / len(r)


def cer(reference: str, hypothesis: str) -> float:
    r, h = _char_tokenize(reference), _char_tokenize(hypothesis)
    if not r:
        return 0.0
    return _edit_distance(r, h) / len(r)


# ---------------------------------------------------------------------------
# Main analysis loop
# ---------------------------------------------------------------------------

def run_analysis(
    audio_dir: Path,
    output_dir: Path,
    ref_dir: Optional[Path],
    mode: str,
    limit: Optional[int],
    skip_tts: bool,
) -> None:
    ensure_dir(output_dir)

    audio_files = sorted(audio_dir.glob("*.wav"))
    if limit:
        audio_files = audio_files[:limit]

    logger.info("Found %d audio files. Mode=%s", len(audio_files), mode)

    results = []
    errors = []

    for idx, audio_path in enumerate(audio_files, 1):
        logger.info("[%d/%d] Processing %s …", idx, len(audio_files), audio_path.name)
        entry: dict = {"filename": audio_path.name}

        # ── STT ────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            stt_result = transcribe(audio_path)
            entry["transcript"]    = stt_result["text"]
            entry["stt_language"]  = stt_result["language"]
            entry["stt_backend"]   = stt_result["backend"]
            entry["stt_latency_s"] = round(time.perf_counter() - t0, 3)
        except Exception as exc:
            logger.error("STT failed for %s: %s", audio_path.name, exc)
            entry["error"] = f"STT: {exc}"
            errors.append(entry)
            continue

        # ── Text processing ────────────────────────────────────────────
        entry["normalized"]    = normalize_text(entry["transcript"])
        entry["dominant_lang"] = detect_dominant_language(entry["transcript"])
        entry["tagged"]        = tag_code_switching(entry["transcript"])

        # ── WER / CER vs reference (if available) ─────────────────────
        if ref_dir:
            ref_file = ref_dir / audio_path.with_suffix(".txt").name
            if ref_file.exists():
                ref_text = ref_file.read_text(encoding="utf-8").strip()
                entry["reference"] = ref_text
                entry["wer"]       = round(wer(ref_text, entry["transcript"]), 4)
                entry["cer"]       = round(cer(ref_text, entry["transcript"]), 4)

        # ── LLM ────────────────────────────────────────────────────────
        t1 = time.perf_counter()
        try:
            llm_input = entry["normalized"] if mode == "normalized" else entry["transcript"]
            llm_result = generate_response(llm_input, mode=mode)  # type: ignore
            entry["llm_response"] = llm_result["response_text"]
            entry["llm_model"]    = llm_result["model"]
            entry["llm_latency_s"] = round(time.perf_counter() - t1, 3)
        except Exception as exc:
            logger.error("LLM failed for %s: %s", audio_path.name, exc)
            entry["llm_response"] = ""
            entry["llm_error"]    = str(exc)

        # ── TTS ────────────────────────────────────────────────────────
        if not skip_tts and entry.get("llm_response"):
            t2 = time.perf_counter()
            try:
                tts_path = synthesise(entry["llm_response"], per_language=True)
                entry["tts_output_path"] = str(tts_path)
                entry["tts_latency_s"]   = round(time.perf_counter() - t2, 3)
            except Exception as exc:
                logger.error("TTS failed for %s: %s", audio_path.name, exc)
                entry["tts_error"] = str(exc)

        entry["total_latency_s"] = round(time.perf_counter() - t0, 3)
        results.append(entry)
        logger.info(
            "  ✓ transcript=%r | lang=%s | wer=%s",
            entry["transcript"][:50],
            entry.get("dominant_lang"),
            entry.get("wer", "N/A"),
        )

    # ── Save results ────────────────────────────────────────────────────
    results_json = output_dir / f"results_{mode}.json"
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "results": results, "errors": errors}, f,
                  ensure_ascii=False, indent=2)
    logger.info("Results saved to %s", results_json)

    # ── Summary CSV ─────────────────────────────────────────────────────
    csv_path = output_dir / f"summary_{mode}.csv"
    fieldnames = [
        "filename", "dominant_lang", "stt_language", "stt_backend",
        "stt_latency_s", "llm_latency_s", "tts_latency_s", "total_latency_s",
        "wer", "cer", "transcript", "llm_response",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    logger.info("Summary CSV saved to %s", csv_path)

    # ── Print summary stats ─────────────────────────────────────────────
    wer_vals = [r["wer"] for r in results if "wer" in r]
    cer_vals = [r["cer"] for r in results if "cer" in r]
    lat_vals = [r["total_latency_s"] for r in results if "total_latency_s" in r]

    print("\n" + "=" * 60)
    print(f"  Analysis complete — mode: {mode}")
    print(f"  Files processed : {len(results)} / {len(audio_files)}")
    print(f"  Errors          : {len(errors)}")
    if wer_vals:
        print(f"  Avg WER         : {sum(wer_vals)/len(wer_vals):.4f}")
        print(f"  Avg CER         : {sum(cer_vals)/len(cer_vals):.4f}")
    if lat_vals:
        print(f"  Avg latency (s) : {sum(lat_vals)/len(lat_vals):.2f}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch pipeline analysis")
    parser.add_argument(
        "--audio-dir", default="data/corpus/audio",
        help="Directory containing .wav audio files",
    )
    parser.add_argument(
        "--ref-dir", default=None,
        help="Directory with reference .txt transcripts (optional)",
    )
    parser.add_argument(
        "--output-dir", default="data/manifests",
        help="Where to save results JSON + CSV",
    )
    parser.add_argument(
        "--mode", default="preserve",
        choices=["preserve", "normalized", "translate"],
        help="LLM response mode",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N files",
    )
    parser.add_argument(
        "--skip-tts", action="store_true",
        help="Skip TTS synthesis (saves time during STT/LLM-only eval)",
    )
    args = parser.parse_args()

    run_analysis(
        audio_dir=Path(args.audio_dir),
        output_dir=Path(args.output_dir),
        ref_dir=Path(args.ref_dir) if args.ref_dir else None,
        mode=args.mode,
        limit=args.limit,
        skip_tts=args.skip_tts,
    )
