<div align="center">

# AI Smart Attendance System

**Multi-Modal Biometric Attendance Platform — Face Recognition (YuNet + SFace), Voice FFT Biometrics, Contactless RFID & Live Analytics**

[![Live GitHub Pages](https://img.shields.io/badge/Live%20Web%20Portal-GitHub%20Pages-14B8A6?style=for-the-badge&logo=github&logoColor=white)](https://bkiran27.github.io/Smart-Attendance-System-Development/)
[![Deploy to Render](https://img.shields.io/badge/Deploy%20Full%20Backend-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://render.com/deploy?repo=https://github.com/BKiran27/Smart-Attendance-System-Development)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)

</div>

---

## Live Working Links

- **GitHub Pages Web Portal (Frontend + Browser Webcam + Analytics):**  
  **[https://bkiran27.github.io/Smart-Attendance-System-Development/](https://bkiran27.github.io/Smart-Attendance-System-Development/)**  
  *(Served from [`docs/index.html`](docs/index.html) via GitHub Pages — demo login: `admin` / `admin123`)*

- **Full Python/Flask + OpenCV Biometric Backend (1-Click Git Deploy):**  
  [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/BKiran27/Smart-Attendance-System-Development)  
  *(Uses [`render.yaml`](render.yaml) + [`Procfile`](Procfile) for Gunicorn + SQLite + YuNet/SFace ONNX inference)*

---

## Why This Project?

Traditional attendance systems rely on manual roll calls or single-factor ID cards that are easy to proxy. **AI Smart Attendance System** combines **three biometric/contactless modalities** in a sleek dark-mode web dashboard without heavy GPU frameworks like PyTorch or TensorFlow:

| Modality | Engine | How It Works |
| :--- | :--- | :--- |
| **Facial Recognition** | **OpenCV YuNet + SFace** | Detects 5 facial landmarks, aligns to `112x112`, extracts 128-D embeddings, and matches via Cosine Similarity (up to 5 samples/student). |
| **Voice Verification** | **20-Band Log FFT + STT** | Extracts normalized log-spaced spectrogram fingerprints + Google Web Speech transcription (`ENABLE_VOICE_FEATURES=true`). |
| **Contactless RFID** | **Serial Tag Mapping** | Maps unique RFID card IDs to student profiles with duplicate-tag protection and Check-In / Check-Out toggling. |

---

## Core Capabilities

- **Live Analytics Dashboard**: Real-time KPI cards (Total Roster, Present, Late, Absent), 7-day trend line chart, and daily status breakdown via Chart.js.
- **Dual Enrollment**: Enroll students via **Browser Live Webcam (`getUserMedia`)** or **Gallery Photo Upload** with automatic single-face validation.
- **Smart Check-In & Check-Out**:
  - **1st Scan** → Logs `Check-In` (`Present` or `Late` against configurable cutoff time, default `09:30`).
  - **2nd Scan** → Logs `Check-Out` on the same day.
  - **Duplicate Guard** → Blocks accidental repeat scans.
- **Privacy by Design**: Raw photos are discarded immediately after computing 128-D `float32` embeddings; Right-to-Erasure cascades deletes across SQLite and `.npy` voiceprints.
- **Reports & Overrides**: Searchable student directory, manual attendance overrides, and one-click **Excel (`.xlsx`)** / **CSV** exports.

---

## Architecture

```text
Smart-Attendance-System-Development/
├── app.py                     # Flask web server, auth, MJPEG/base64 routes, CLI commands
├── src/
│   ├── face_engine.py         # YuNet detector + SFace 128-D embedding matcher
│   ├── voice_engine.py        # 20-band log-FFT voiceprint extractor & STT
│   └── database.py            # SQLite schema, migrations, check-in/out & analytics
├── templates/ & static/       # Full Jinja2 dark-mode UI + Chart.js + HTML5 webcam
├── docs/index.html            # Self-contained static web portal for GitHub Pages
├── .github/workflows/pages.yml# Automated GitHub Pages deployment on push to main
├── render.yaml & Procfile     # Production Gunicorn deployment config
└── verify_system.py           # Automated verification suite
```

---

## Quick Local Setup (Full Python Backend)

```bash
# 1. Clone the repository
git clone https://github.com/BKiran27/Smart-Attendance-System-Development.git
cd Smart-Attendance-System-Development

# 2. Create & activate virtual environment
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create an admin account
flask --app app create-admin

# 5. Launch the server
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser. *(YuNet & SFace ONNX models ~40 MB download automatically to `models/` on first run.)*

---

## Production Environment Variables

| Variable | Description | Default |
| :--- | :--- | :--- |
| `APP_ENV` | Set to `production` to enforce strict `SECRET_KEY` & secure cookies | `development` |
| `SECRET_KEY` | Flask session signing key (required in production) | Ephemeral |
| `ADMIN_USERNAME` | Optional non-interactive admin username bootstrap | — |
| `ADMIN_PASSWORD` | Optional non-interactive admin password bootstrap | — |
| `ENABLE_VOICE_FEATURES` | Set `true` when host microphone hardware is present | `false` |
