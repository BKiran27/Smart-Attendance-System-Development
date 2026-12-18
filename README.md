# AI Smart Attendance System (Multi-Modal Biometric Web Platform)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![SQLite](https://img.shields.io/badge/SQLite-Local%20DB-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)

A full-stack, privacy-first **Multi-Modal Smart Attendance System** built with **Flask**, **OpenCV DNN (YuNet + SFace)**, **Acoustic Voice Verification**, **Contactless RFID Tagging**, and **SQLite**. Designed with a responsive dark-mode analytics dashboard, real-time scanning, and zero heavy deep-learning frameworks (no PyTorch or TensorFlow required).

---

## Live Demo

> **Live Application:** _Deployment pending Railway authentication — link will be added here once live._
>
> **Demo Admin Credentials:**
> - **Username:** `admin`
> - **Password:** `admin123` *(or your configured `ADMIN_PASSWORD`)*

---

## Key Features

- **Analytics Dashboard**: Live KPI cards (Total Roster, Present Today, Late Check-Ins, Absent), 7-day attendance trend charts, and daily status breakdown powered by **Chart.js**.
- **Deep Learning Face Recognition (YuNet + SFace)**:
  - **YuNet** CNN face detector with 5-point facial landmark alignment.
  - **SFace** 128-dimensional embedding extraction with Cosine Similarity matching.
  - Supports **up to 5 face samples per student** for high-accuracy recognition across angles and lighting.
- **Dual Face Enrollment Modes**:
  - **Browser Live Webcam (HTML5 `getUserMedia`)**: Capture snapshots directly in the browser without locking server camera resources.
  - **Gallery Photo Upload**: Upload existing student photos from disk with automatic single-face validation.
- **Acoustic Voice Biometrics**:
  - Records 3 voice samples, extracts normalized **20-band log-spaced FFT spectrogram fingerprints**, and verifies speakers via Cosine Similarity + Google Web Speech transcription (enabled via `ENABLE_VOICE_FEATURES=true` when host audio hardware is available).
- **Contactless RFID Card Integration**:
  - Map unique RFID serial tags to student profiles with duplicate-tag protection and an interactive RFID tap simulator.
- **Intelligent Check-In / Check-Out Engine**:
  - **1st Scan**: Marks `Check-In` (`Present` or `Late` based on configurable cutoff time, default `09:30`).
  - **2nd Scan**: Marks `Check-Out` on the same day.
  - **Duplicate Guard**: Prevents accidental double-logging after check-out.
- **Directory, Manual Overrides & Exports**:
  - Searchable student profiles, manual attendance status overrides, cascade profile deletion (Right to Erasure), and one-click **Excel (`.xlsx`)** & **CSV** report exports.

---

## System Architecture

```text
+-------------------------------------------------------------------+
|                     Flask Web Application (app.py)                |
|  Auth (Flask-Login) | Dashboard | Scanner | Enroll | Logs/Export  |
+------------------+--------------------+--------------------+------+
                   |                    |                    |
        +----------v-------+  +---------v--------+  +--------v--------+
        |   Face Engine    |  |   Voice Engine   |  |  RFID & Logs    |
        |  YuNet + SFace   |  |  20-Band Log FFT |  |  Tag Mapping    |
        | (128-D Cosine)   |  |  + Speech-to-Txt |  |  Check-In/Out   |
        +----------+-------+  +---------+--------+  +--------+--------+
                   |                    |                    |
                   +--------------------+--------------------+
                                        |
                             +----------v----------+
                             |   SQLite Database   |
                             | data/attendance.db  |
                             +---------------------+
```

---

## Privacy & Security by Design

- **No Raw Face Photos Stored**: Uploaded or captured images are processed in memory/temp storage to compute 128-D `float32` mathematical embeddings, then immediately discarded.
- **Right to Erasure**: Deleting a student profile cascades across attendance logs and deletes stored `.npy` voiceprints.
- **Hardened Session & CSRF Protection**: Secured behind `Flask-Login`, `HttpOnly` / `SameSite=Lax` cookies, CSRF tokens, and hashed password storage (`werkzeug.security`).

---

## Database Schema (`data/attendance.db`)

| Table | Purpose | Key Columns |
| :--- | :--- | :--- |
| `accounts` | Admin authentication | `id`, `username`, `password_hash` |
| `students` | Student roster & biometrics | `student_id` (PK), `name`, `department`, `face_embeddings`, `rfid_tag`, `voiceprint_path`, `enroll_date` |
| `attendance` | Daily check-in / check-out logs | `id`, `student_id` (FK), `date`, `check_in_time`, `check_out_time`, `status`, `method` |
| `settings` | System thresholds & cutoff | `key`, `value` (`late_cutoff_time`, `confidence_threshold`, `voice_threshold`) |

---

## Local Installation & Setup

### Prerequisites
- Python 3.11+
- Webcam & Microphone (optional for browser capture / voice enrollment)

### Quick Start

1. **Clone the repository**:
   ```bash
   git clone https://github.com/BKiran27/Smart-Attendance-System-Development.git
   cd Smart-Attendance-System-Development
   ```

2. **Create and activate a virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**:
   ```bash
   python app.py
   ```
   > *On first launch, YuNet and SFace ONNX models (~40 MB) are automatically downloaded to `models/`.*

5. **Open in Browser**:
   Navigate to `http://127.0.0.1:5000` and sign in with `admin` / `admin123`.

---

## Cloud Deployment (Railway / Gunicorn)

This repository includes a production `Procfile` configured for Gunicorn:

```text
web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

Environment variables supported in production:
- `APP_ENV=production`
- `SECRET_KEY=<your-random-secret>` *(required when `APP_ENV=production`)*
- `ENABLE_VOICE_FEATURES=false` *(recommended on headless cloud containers without audio hardware)*

---

## Automated Verification

Run the built-in 7-step verification suite covering DB initialization, multi-sample face enrollment, RFID duplicate blocking, check-in/check-out transitions, voice FFT matching, manual overrides, and cascade deletion:

```bash
python verify_system.py
```
