# Smart Attendance System

A locally operated attendance application built with Flask, SQLite, OpenCV YuNet, and OpenCV SFace. The existing face-recognition engine and desktop client are retained; the repository also contains a Flask web console for student enrollment, attendance scanning, roster administration, and report exports.

> **Deployment status:** Not deployed. There is no verified public application URL. The current camera implementation accesses the machine running Flask, so a public deployment needs browser-side camera capture and a production hosting/database configuration first.

## What works today

- Admin sign-in backed by Werkzeug password hashes; create the first administrator using the CLI below. There is no shipped default account.
- Student enrollment from a single-face image or the local camera, storing SFace feature vectors rather than enrollment photos.
- YuNet face detection and SFace alignment/feature extraction and cosine-similarity matching.
- SQLite student records, attendance logs, late classification, and one attendance record per student/date.
- Dashboard summary, roster/profile views, date-filtered attendance logs, and CSV/XLSX exports.
- Optional RFID tag association, explicit check-in/check-out actions, and manual attendance status correction. The RFID control is a manual tag-entry simulation, not a hardware reader integration.
- Voice enrollment/check-in code is retained but disabled by default. If enabled, audio is recorded using the host machine's microphone and speech is transcribed through Google Web Speech API; do not enable it without appropriate notice, consent, and privacy review.
- A legacy CustomTkinter desktop client remains in `src/gui.py`.

The application currently provides one administrator login role. Faculty/student portals, QR sessions, approval workflows, notifications, prediction/insight features, PostgreSQL, and a production REST API are not implemented. Dashboard figures are computed from SQLite records; they do not represent predicted or fabricated attendance.

## Architecture

```text
Browser ── Flask/Jinja web console ── SQLite (student records, settings, attendance)
                    │
                    ├── OpenCV YuNet: face detection + landmarks
                    └── OpenCV SFace: landmark alignment + 128D feature extraction

Local desktop client ── same SQLite database and YuNet/SFace engine
```

The scanner currently opens the server host's camera through OpenCV and streams frames to the browser. This works for a local single-machine setup; it is not a suitable multi-user cloud camera architecture. Face embeddings are stored as SQLite BLOB values and are **not encrypted at rest**. Treat the database as sensitive biometric data, restrict filesystem access, and do not deploy it with real student data until encryption, access controls, retention, consent, and institution policy have been reviewed.

## Technology

- Python, Flask, Flask-Login, Jinja templates
- SQLite for local persistence
- OpenCV DNN face detection (YuNet) and recognition (SFace), ONNX
- NumPy, pandas, and openpyxl for embedding operations and exports
- CustomTkinter for the retained desktop application

## Local setup

Requirements: Python 3.10+ and a working camera for local scanning. Audio features, when explicitly enabled, also require a compatible microphone and audio dependencies.

```bash
git clone https://github.com/BKiran27/Smart-Attendance-System-Development.git
cd Smart-Attendance-System-Development
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
flask --app app create-admin
flask --app app run --host 127.0.0.1
```

Open `http://127.0.0.1:5000`. The first use of `FaceEngine` downloads the YuNet and SFace ONNX models into `models/`. Review the model source and licensing before redistributing them.

The SQLite database defaults to `data/attendance.db`; set `ATTENDANCE_DB_PATH` to use another path. `SECRET_KEY` should be a long, unique secret supplied by the environment. For production, also set `APP_ENV=production` and serve only behind HTTPS; production startup fails if `SECRET_KEY` is missing. Do not commit environment files or secrets.

The optional voice paths are off by default. `ENABLE_VOICE_FEATURES=true` enables server-microphone capture and audio transcription through Google Web Speech API. This transmits voice audio to an external provider and is not a local-only biometric workflow.

## Tests

Run the focused SQLite tests with:

```bash
python -m unittest discover -s tests -v
```

The tests cover duplicate-scan idempotency, administrator password provisioning, and migration of legacy timestamp-based attendance rows.

## Security and privacy

- No default administrator password is seeded. Create an account with `flask --app app create-admin`; passwords shorter than 12 characters are rejected.
- Flask session cookies are HTTP-only and same-site; secure cookies are enabled with `APP_ENV=production`.
- State-changing form and JSON requests require a session CSRF token.
- Upload size is capped, temporary enrollment images use server-generated filenames and are removed after processing, and enrollment rejects anything other than exactly one detected face.
- Database and biometric-vector files are local and unencrypted at rest. Backups and filesystem permissions are the operator's responsibility.
- Voice processing is disabled unless explicitly enabled and uses an external speech-to-text service when enabled.
- The system does not currently implement role separation, enrollment consent records, biometric encryption, audit trails for administrative corrections, rate limiting, or an alternate no-biometric student enrollment workflow. Do not use it as a production institutional system until those controls are added and reviewed.

## Deployment

No hosting provider, production database, deployment secrets, or verified live URL are configured in this repository. GitHub Pages cannot host the Python/OpenCV backend. A real production deployment requires, at minimum:

1. Replace server-host camera capture with browser `getUserMedia` capture over HTTPS and a protected recognition endpoint.
2. Select a Python-compatible host and managed database; configure secrets, HTTPS, CORS, backups, and access controls.
3. Review biometric consent, retention/deletion, encryption at rest, role permissions, audit logs, and rate limits.
4. Configure and verify the host's deployment pipeline and test the live service from a fresh browser session.

Until those steps succeed, this README intentionally does not advertise a live URL.

## Development roadmap

1. Introduce browser camera capture and a versioned REST API while retaining YuNet/SFace.
2. Add explicit biometric consent and a functional non-biometric enrollment/attendance path.
3. Add role-based administrator, faculty, and student accounts with account management and audit trails.
4. Add class/subject/session models, time-limited server-validated QR attendance, correction approval, and notifications.
5. Add data-backed analytics and exports, then evaluate predictions only against real historical records.
6. Add deployment automation and production hosting after platform configuration and security review.
