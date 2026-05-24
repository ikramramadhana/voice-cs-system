"""
gradio_app/app.py — Gradio UI (Enhanced) for Code-Switching Speech-to-Speech System

Run:
    python gradio_app/app.py
"""
import uuid
import os
import json
import requests
from pathlib import Path
import gradio as gr

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8081")

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — Dark refined theme with emerald/teal accent
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

/* ── Root Variables ── */
:root {
    --bg-deep:    #0a0f14;
    --bg-panel:   #0e1720;
    --bg-card:    #131f2b;
    --bg-input:   #172030;
    --border:     #1e3040;
    --border-lit: #2a4a60;
    --accent:     #00d4aa;
    --accent-dim: #007a62;
    --accent-glow:#00d4aa30;
    --text-main:  #d4e8f0;
    --text-sub:   #7a9db5;
    --text-dim:   #3a5570;
    --red:        #ff5466;
    --yellow:     #f0c040;
    --font-main: 'IBM Plex Sans', sans-serif;
    --font-mono: 'IBM Plex Mono', monospace;
    --radius: 10px;
    --transition: 0.2s ease;
}

/* ── Base ── */
body, .gradio-container {
    background: var(--bg-deep) !important;
    color: var(--text-main) !important;
    font-family: var(--font-main) !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

/* ── Header ── */
.app-header {
    text-align: center;
    padding: 36px 24px 20px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 8px;
}

.app-header h1 {
    font-family: var(--font-mono) !important;
    font-size: 1.8rem !important;
    font-weight: 600 !important;
    color: var(--accent) !important;
    letter-spacing: -0.5px;
    margin-bottom: 6px;
}

.app-header .subtitle {
    font-size: 0.88rem;
    color: var(--text-sub);
    font-family: var(--font-mono);
    letter-spacing: 1px;
}

.lang-badge {
    display: inline-block;
    background: var(--accent-glow);
    color: var(--accent);
    border: 1px solid var(--accent-dim);
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.75rem;
    font-family: var(--font-mono);
    margin: 0 3px;
}

/* ── Panels ── */
.panel-box {
    background: var(--bg-panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 20px !important;
    margin-bottom: 16px !important;
}

.panel-box:hover {
    border-color: var(--border-lit) !important;
}

/* ── Tabs ── */
.tab-nav {
    background: var(--bg-panel) !important;
    border-bottom: 1px solid var(--border) !important;
    border-radius: var(--radius) var(--radius) 0 0 !important;
}

.tab-nav button {
    font-family: var(--font-mono) !important;
    font-size: 0.82rem !important;
    color: var(--text-sub) !important;
    background: transparent !important;
    border: none !important;
    padding: 12px 20px !important;
    transition: var(--transition) !important;
    border-bottom: 2px solid transparent !important;
}

.tab-nav button:hover {
    color: var(--text-main) !important;
}

.tab-nav button.selected {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
    background: transparent !important;
}

/* ── Inputs / Textareas ── */
input, textarea, .gr-input, .gr-text-input {
    background: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-main) !important;
    border-radius: 8px !important;
    font-family: var(--font-main) !important;
    font-size: 0.9rem !important;
    transition: var(--transition) !important;
}

input:focus, textarea:focus {
    border-color: var(--accent-dim) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
    outline: none !important;
}

/* ── Labels ── */
label span, .gr-form label, .block label span {
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: var(--text-sub) !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
}

/* ── Buttons ── */
.gr-button-primary, button.primary {
    background: var(--accent) !important;
    color: #001a14 !important;
    font-family: var(--font-mono) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 12px 28px !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s !important;
    cursor: pointer !important;
}

.gr-button-primary:hover, button.primary:hover {
    background: #00f0c3 !important;
    box-shadow: 0 0 20px var(--accent-glow) !important;
    transform: translateY(-1px) !important;
}

.gr-button-secondary, button.secondary {
    background: transparent !important;
    color: var(--accent) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.82rem !important;
    border: 1px solid var(--accent-dim) !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    transition: all 0.2s !important;
}

.gr-button-secondary:hover, button.secondary:hover {
    background: var(--accent-glow) !important;
    border-color: var(--accent) !important;
}

/* ── Radio buttons ── */
.gr-radio label, .gr-checkbox label {
    color: var(--text-main) !important;
    font-size: 0.88rem !important;
    font-family: var(--font-main) !important;
}

.gr-radio input[type="radio"]:checked + label,
.gr-radio .selected {
    color: var(--accent) !important;
}

/* ── Audio component ── */
.gr-audio {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* ── Code / JSON output ── */
.gr-code, code, pre {
    background: var(--bg-card) !important;
    color: var(--accent) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.82rem !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

/* ── Status indicator dots ── */
.status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}
.status-ok   { background: var(--accent); box-shadow: 0 0 8px var(--accent); }
.status-err  { background: var(--red); box-shadow: 0 0 8px var(--red); }
.status-warn { background: var(--yellow); box-shadow: 0 0 8px var(--yellow); }

/* ── Section divider ── */
.divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 16px 0;
}

/* ── Footer ── */
.app-footer {
    text-align: center;
    padding: 20px;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--text-dim);
    border-top: 1px solid var(--border);
    margin-top: 24px;
}

/* ── Info box ── */
.info-row {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 16px;
}
.info-chip {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 14px;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--text-sub);
}
.info-chip span {
    color: var(--accent);
    font-weight: 600;
}

/* ── Result output blocks ── */
.gr-textbox textarea {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-main) !important;
    font-family: var(--font-main) !important;
    font-size: 0.9rem !important;
    line-height: 1.6 !important;
}

/* scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-deep); }
::-webkit-scrollbar-thumb { background: var(--border-lit); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent-dim); }
"""

# ─────────────────────────────────────────────────────────────────────────────
# Backend calls
# ─────────────────────────────────────────────────────────────────────────────

def call_voice_chat(audio_path: str, mode: str, use_tagging: bool):
    if audio_path is None:
        return None, "⚠️ Tidak ada audio yang diunggah.", "", "", ""

    with open(audio_path, "rb") as f:
        files = {"audio": (Path(audio_path).name, f, "audio/wav")}
        data = {"mode": mode, "use_tagging": str(use_tagging).lower()}
        try:
            resp = requests.post(
                f"{BACKEND_URL}/voice-chat",
                files=files, data=data, timeout=600,
            )
        except requests.ConnectionError:
            return None, "❌ Tidak dapat terhubung ke backend. Pastikan backend berjalan.", "", "", ""

    if resp.status_code != 200:
        return None, f"❌ Backend error {resp.status_code}: {resp.text}", "", "", ""

    transcript   = resp.headers.get("X-Transcript", "(no transcript)")
    normalized   = resp.headers.get("X-Normalized", "")
    llm_response = resp.headers.get("X-LLM-Response", "")
    dominant     = resp.headers.get("X-Dominant-Lang", "")

    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_path = temp_dir / f"tts_{uuid.uuid4().hex}.wav"
    with open(out_path, "wb") as f:
        f.write(resp.content)

    return str(out_path.resolve()), transcript, normalized, llm_response, dominant


def call_transcribe_only(audio_path: str):
    if audio_path is None:
        return "⚠️ Tidak ada audio yang diunggah.", "", "", ""

    with open(audio_path, "rb") as f:
        files = {"audio": (Path(audio_path).name, f, "audio/wav")}
        try:
            resp = requests.post(f"{BACKEND_URL}/transcribe", files=files, timeout=120)
        except requests.ConnectionError:
            return "❌ Tidak dapat terhubung ke backend.", "", "", ""

    if resp.status_code != 200:
        return f"❌ Error {resp.status_code}: {resp.text}", "", "", ""

    data = resp.json()
    tagged_str = json.dumps(data.get("tagged", []), ensure_ascii=False, indent=2)
    return (
        data.get("transcript", ""),
        data.get("normalized", ""),
        data.get("dominant_lang", ""),
        tagged_str,
    )


def fetch_logs():
    try:
        resp = requests.get(f"{BACKEND_URL}/logs?limit=20", timeout=10)
        entries = resp.json().get("entries", [])
        return json.dumps(entries, ensure_ascii=False, indent=2)
    except Exception as exc:
        return f"Error fetching logs: {exc}"


def check_health():
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if resp.status_code == 200:
            return "🟢  Backend ONLINE — siap menerima request"
        return f"🔴  Backend merespons dengan status {resp.status_code}"
    except Exception:
        return "🔴  Backend OFFLINE — jalankan: uvicorn app.main:app --host 127.0.0.1 --port 8081"


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

with gr.Blocks(
    title="CS Speech-to-Speech System",
    css=CUSTOM_CSS,
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
    ),
) as demo:

    # ── Header ──────────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="app-header">
        <h1>🎙 CODE-SWITCHING SPEECH-TO-SPEECH</h1>
        <div class="subtitle">MULTILINGUAL PIPELINE</div>
        <div style="margin-top:10px;">
            <span class="lang-badge">🇮🇩 Bahasa Indonesia</span>
            <span class="lang-badge">🇬🇧 English</span>
            <span class="lang-badge">🕌 Arabic</span>
        </div>
        <p style="color:#7a9db5;font-size:0.85rem;margin-top:12px;font-family:'IBM Plex Sans',sans-serif;">
            Rekam atau unggah ujaran code-switching → sistem mentranskripsi, menghasilkan respons via Gemini, lalu berbicara balik kepada Anda.
        </p>
    </div>
    """)

    # ── Status bar ──────────────────────────────────────────────────────────
    with gr.Row():
        status_out = gr.Textbox(
            value=check_health(),
            label="STATUS BACKEND",
            interactive=False,
            scale=4,
        )
        check_btn = gr.Button("⟳ Cek Status", scale=1, variant="secondary")
    check_btn.click(fn=check_health, outputs=status_out)

    gr.HTML("<hr class='divider'/>")

    # ── Tabs ────────────────────────────────────────────────────────────────
    with gr.Tabs():

        # ── Tab 1: Full Pipeline ─────────────────────────────────────────
        with gr.TabItem("🔄  Full Pipeline  (STT → LLM → TTS)"):
            gr.HTML("""
            <div class="info-row">
                <div class="info-chip">STT: <span>Whisper medium</span></div>
                <div class="info-chip">LLM: <span>Gemini 2.5-flash</span></div>
                <div class="info-chip">TTS: <span>Coqui tacotron2-DDC</span></div>
                <div class="info-chip">Backend: <span>FastAPI :8081</span></div>
            </div>
            """)

            with gr.Row():
                # Left column — input
                with gr.Column(scale=1):
                    gr.HTML("<p style='font-family:IBM Plex Mono;font-size:0.75rem;color:#7a9db5;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;'>INPUT</p>")
                    audio_in = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="Audio Input",
                    )

                    gr.HTML("<p style='font-family:IBM Plex Mono;font-size:0.75rem;color:#7a9db5;letter-spacing:1px;text-transform:uppercase;margin:14px 0 6px;'>Response Mode</p>")
                    mode_sel = gr.Radio(
                        choices=["preserve", "normalized", "translate"],
                        value="preserve",
                        label="",
                        info="preserve = pertahankan code-switching  |  normalized = Bahasa Indonesia  |  translate = English",
                    )
                    tagging_cb = gr.Checkbox(
                        label="Enable language tagging (kirim tagged tokens ke LLM)",
                        value=False,
                    )
                    run_btn = gr.Button("▶  Jalankan Pipeline", variant="primary", size="lg")

                # Right column — output
                with gr.Column(scale=1):
                    gr.HTML("<p style='font-family:IBM Plex Mono;font-size:0.75rem;color:#7a9db5;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;'>OUTPUT</p>")
                    audio_out = gr.Audio(
                        label="🔊  System Response (TTS)",
                        type="filepath",
                        interactive=False,
                    )
                    transcript_box = gr.Textbox(
                        label="📝  STT Transcript",
                        interactive=False,
                        placeholder="Hasil transkripsi Whisper akan muncul di sini...",
                    )
                    normalized_box = gr.Textbox(
                        label="🔤  Normalized Text",
                        interactive=False,
                        placeholder="Teks yang telah dinormalisasi...",
                    )
                    llm_box = gr.Textbox(
                        label="🤖  LLM Response",
                        interactive=False,
                        lines=5,
                        placeholder="Respons dari Gemini akan muncul di sini...",
                    )
                    lang_box = gr.Textbox(
                        label="🌐  Dominant Language",
                        interactive=False,
                        placeholder="ID / EN / AR",
                    )

            run_btn.click(
                fn=call_voice_chat,
                inputs=[audio_in, mode_sel, tagging_cb],
                outputs=[audio_out, transcript_box, normalized_box, llm_box, lang_box],
            )

        # ── Tab 2: STT Only ──────────────────────────────────────────────
        with gr.TabItem("🎤  STT Only"):
            gr.HTML("""
            <p style='font-family:IBM Plex Sans;font-size:0.88rem;color:#7a9db5;margin-bottom:16px;'>
                Uji komponen Speech-to-Text saja tanpa memanggil LLM dan TTS. 
                Hasil berupa transkripsi mentah, teks ternormalisasi, bahasa dominan, dan tagged tokens per kata.
            </p>
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    stt_audio = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="Audio Input",
                    )
                    stt_btn = gr.Button("🔍  Transkripsi", variant="primary")

                with gr.Column(scale=1):
                    stt_transcript = gr.Textbox(
                        label="📝  Raw Transcript",
                        interactive=False,
                        placeholder="Transkripsi mentah dari Whisper...",
                    )
                    stt_normalized = gr.Textbox(
                        label="🔤  Normalized",
                        interactive=False,
                        placeholder="Teks ternormalisasi (huruf kecil, bersih)...",
                    )

            with gr.Row():
                stt_lang = gr.Textbox(
                    label="🌐  Dominant Language",
                    interactive=False,
                    scale=1,
                )
                stt_tagged = gr.Code(
                    label="🏷️  Tagged Tokens (JSON)",
                    language="json",
                    interactive=False,
                    lines=8,
                    scale=2,
                )

            stt_btn.click(
                fn=call_transcribe_only,
                inputs=[stt_audio],
                outputs=[stt_transcript, stt_normalized, stt_lang, stt_tagged],
            )

        # ── Tab 3: Pipeline Logs ─────────────────────────────────────────
        with gr.TabItem("📋  Pipeline Logs"):
            gr.HTML("""
            <p style='font-family:IBM Plex Sans;font-size:0.88rem;color:#7a9db5;margin-bottom:16px;'>
                Log seluruh request pipeline yang telah diproses, mencakup status, hasil setiap tahap, 
                dan timestamp. Maksimal 20 entri terbaru ditampilkan.
            </p>
            """)

            with gr.Row():
                log_btn = gr.Button("⟳  Refresh Logs", variant="primary")
                gr.HTML("<div></div>")

            log_output = gr.Code(
                label="📄  Recent Log Entries",
                language="json",
                interactive=False,
                lines=25,
            )
            log_btn.click(fn=fetch_logs, outputs=[log_output])

    # ── Footer ──────────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="app-footer">
        Muhammad Ikram Ramadhana Friyan &nbsp;·&nbsp; NPM: 2308107010055 &nbsp;·&nbsp;
        NLP Praktikum UAS 2025/2026 Genap &nbsp;·&nbsp; Informatika — Universitas Syiah Kuala
    </div>
    """)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)