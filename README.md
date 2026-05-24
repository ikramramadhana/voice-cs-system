# 🎙️ Voice Code-Switching System

**Multilingual Speech-to-Speech Pipeline — ID / EN / AR**
NLP Praktikum UAS 2025/2026 Genap — Universitas Syiah Kuala

---

## Deskripsi

Sistem end-to-end yang menerima ujaran *code-switching* Bahasa Indonesia, Inggris, dan Arab, memprosesnya melalui pipeline **STT → (normalisasi/tagging) → LLM → TTS**, lalu mengembalikan respons suara.

---

## Struktur Proyek

```
voice-cs-system/
├── app/
│   ├── main.py          # FastAPI backend — endpoint /voice-chat & /transcribe
│   ├── stt.py           # Speech-to-Text (whisper.cpp / openai-whisper)
│   ├── llm.py           # LLM (Google Gemini API)
│   ├── tts.py           # Text-to-Speech (Coqui TTS)
│   ├── utils.py         # Language detection, normalisasi, tagging, helpers
│   └── coqui_tts/       # Model lokal Coqui TTS (checkpoint, config, speakers)
├── log/                 # Log pipeline (pipeline_log.jsonl)
├── data/
│   ├── corpus/
│   │   ├── audio/       # File .wav per peserta: {id}_{utteranceid}.wav
│   │   └── transcripts/ # Reference transcripts (reference.json)
│   ├── manifests/       # Output analisis (results_*.json, summary_*.csv)
│   └── tts_output/      # Audio TTS yang dihasilkan
├── models/
│   └── whisper.cpp/     # Repo & binary whisper.cpp
├── gradio_app/
│   └── app.py           # UI Gradio (opsional)
├── analisis_pipeline.py # Script batch analisis seluruh corpus
├── .env.example         # Template environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone & Virtual Environment

```bash
git clone <repo-url>
cd voice-cs-system

python3 -m venv env
source env/bin/activate        # Linux/macOS
# env\Scripts\activate         # Windows

pip install -r requirements.txt
pip install -U google-genai
# Fix transformer compatibility untuk Coqui TTS 0.27:
pip install transformers==5.0.0
```

### 2. Environment Variables

```bash
cp .env.example .env
# Edit .env dan isi GEMINI_API_KEY
```

> **PENTING:** Jangan pernah commit `.env` ke Git!

### 3. Whisper.cpp

```bash
git clone https://github.com/ggml-org/whisper.cpp.git models/whisper.cpp
cd models/whisper.cpp

cmake -B build
cmake --build build --config Release

# Download model (sesuaikan dengan kemampuan perangkat):
./models/download-ggml-model.sh large-v3-turbo   # GPU/RAM besar
# ./models/download-ggml-model.sh small           # CPU terbatas
cd ../..
```

### 4. Coqui TTS

Model akan di-download otomatis saat pertama dijalankan (`tts_models/id/cv/vits`).

Untuk model lokal, taruh file di `app/coqui_tts/` dan atur path di `.env`:
```
TTS_MODEL_PATH=app/coqui_tts/checkpoint_100000.pth
TTS_CONFIG_PATH=app/coqui_tts/config.json
TTS_SPEAKERS_PATH=app/coqui_tts/speakers.pth
```

---

## Menjalankan

### Backend (FastAPI)

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoint tersedia di `http://localhost:8000/docs`

### Frontend Gradio (opsional)

```bash
# Pastikan backend sudah berjalan
python gradio_app/app.py
# Buka http://localhost:7860
```

### Analisis Batch (seluruh corpus)

```bash
python analisis_pipeline.py \
    --audio-dir  data/corpus/audio \
    --ref-dir    data/corpus/transcripts \
    --output-dir data/manifests \
    --mode       preserve

# Opsi lain:
# --mode normalized   → normalisasi ke Bahasa Indonesia
# --mode translate    → terjemahkan ke Inggris
# --limit 20          → hanya proses 20 file pertama
# --skip-tts          → lewati TTS (evaluasi STT+LLM saja)
```

---

## Endpoint API

| Method | Path | Deskripsi |
|--------|------|-----------|
| `GET`  | `/health` | Health check |
| `POST` | `/transcribe` | STT only — upload audio, terima transkrip |
| `POST` | `/voice-chat` | Full pipeline — audio → speech response |
| `GET`  | `/logs` | Lihat log pipeline terakhir |

### Contoh `/voice-chat` dengan curl

```bash
curl -X POST http://localhost:8000/voice-chat \
  -F "audio=@data/corpus/audio/2030_audio01.wav" \
  -F "mode=preserve" \
  -F "use_tagging=false" \
  --output response.wav
```

---

## Mode Operasional

| Mode | Deskripsi |
|------|-----------|
| `preserve` | Pertahankan pola code-switching dalam respons |
| `normalized` | Normalisasi respons ke Bahasa Indonesia |
| `translate` | Terjemahkan dan jawab dalam Bahasa Inggris (opsional) |

---

## Penamaan File Audio

```
{id}_{utteranceid}.wav
```

- `id` = 2 digit awal + 2 digit akhir NPM (contoh: `2030`)
- `utteranceid` = ID dari daftar ujaran (contoh: `audio01`)

**Contoh:** `2030_audio01.wav`

**Ujaran wajib (6 pertama):** `audio01` s.d. `audio06`

---

## Evaluasi

| Komponen | Metrik |
|----------|--------|
| STT | WER (Word Error Rate), CER (Character Error Rate) |
| LLM | Kualitas respons (penilaian manual) |
| TTS | Naturalness (penilaian subjektif) |
| End-to-end | Latency (detik), Intelligibility |

Hasil analisis tersimpan di `data/manifests/results_{mode}.json` dan `summary_{mode}.csv`.

---

## Tips & Catatan

- Gunakan Python 3.11 untuk kompatibilitas semua library.
- Coqui TTS 0.27 butuh `transformers==5.0.0` — install setelah coqui-tts.
- Gunakan `gemini-2.0-flash` untuk RPM yang lebih longgar.
- Atur `RPM_SLEEP` di `.env` jika terkena rate limit.
- Semua path menggunakan `os.path` agar portabel di Windows dan Linux.
- File audio temp otomatis dihapus setelah setiap request.

---

*Disusun untuk UAS Praktikum NLP 2025/2026 Genap — Informatika, Universitas Syiah Kuala*
