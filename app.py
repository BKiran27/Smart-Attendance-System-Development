# app.py
import os
import cv2
import time
import shutil
import secrets
import hmac
import re
import click
import pandas as pd
from datetime import datetime
from flask import (
    Flask, abort, render_template, request, redirect, url_for, flash, jsonify,
    Response, session
)
from flask_login import (
    LoginManager, UserMixin, login_user, login_required, logout_user, current_user
)
from werkzeug.security import check_password_hash

import src.database as db
from src.face_engine import FaceEngine
import src.voice_engine as voice

app = Flask(__name__)
app_env = os.environ.get("APP_ENV", "development").lower()
secret_key = os.environ.get("SECRET_KEY")
if not secret_key and app_env == "production":
    raise RuntimeError("SECRET_KEY must be configured when APP_ENV=production.")
if not secret_key:
    secret_key = secrets.token_hex(32)
    app.logger.warning("Using an ephemeral development SECRET_KEY; configure SECRET_KEY to persist sessions.")

app.config.update(
    SECRET_KEY=secret_key,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=app_env == "production",
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,
    ENABLE_VOICE_FEATURES=os.environ.get("ENABLE_VOICE_FEATURES", "").lower() == "true",
)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# Ensure temp voice directory exists
@app.context_processor
def inject_csrf_token():
    def csrf_token():
        token = session.get("_csrf_token")
        if token is None:
            token = secrets.token_urlsafe(32)
            session["_csrf_token"] = token
        return token
    return {"csrf_token": csrf_token}


@app.before_request
def protect_state_changes():
    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return
    expected = session.get("_csrf_token", "")
    supplied = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        abort(400, description="Missing or invalid CSRF token.")


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "microphone=(), geolocation=()")
    if current_user.is_authenticated:
        response.headers["Cache-Control"] = "no-store"
    return response


@app.cli.command("create-admin")
@click.option("--username", prompt=True)
@click.option("--password", prompt=True, hide_input=True, confirmation_prompt=True)
def create_admin_command(username, password):
    """Create an administrator without a shipped default credential."""
    db.init_db()
    created, message = db.create_admin_account(username, password)
    click.echo(message)
    if not created:
        raise click.ClickException(message)


TEMP_VOICE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "temp_voice")
os.makedirs(TEMP_VOICE_DIR, exist_ok=True)

# Initialize database on module load (required for Gunicorn / WSGI deployments)
db.init_db()
if os.environ.get("ADMIN_USERNAME") and os.environ.get("ADMIN_PASSWORD"):
    db.create_admin_account(os.environ["ADMIN_USERNAME"], os.environ["ADMIN_PASSWORD"])

class Account(UserMixin):
    def __init__(self, row):
        self.id = row['id']
        self.username = row['username']

@login_manager.user_loader
def load_user(user_id):
    row = db.get_account_by_id(user_id)
    return Account(row) if row else None

# ---------- Camera Sharing Manager ----------
class CameraManager:
    def __init__(self):
        self.cap = None
        self.active_users = 0
        
    def start_stream(self):
        if self.cap is None or not self.cap.isOpened():
            # Open first available camera
            self.cap = cv2.VideoCapture(0)
            time.sleep(0.5) # Allow warmup
        self.active_users += 1
        return self.cap
        
    def stop_stream(self):
        self.active_users -= 1
        if self.active_users <= 0:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
            self.cap = None
            self.active_users = 0

camera_manager = CameraManager()

def valid_student_id(value):
    return bool(value and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value))


def json_payload():
    payload = request.get_json(silent=True)
    return payload if isinstance(payload, dict) else {}


def payload_text(payload, key):
    value = payload.get(key, "")
    return value.strip() if isinstance(value, str) else ""

# ---------- MJPEG Stream Generators ----------
def gen_video_frames():
    cap = camera_manager.start_stream()
    engine = FaceEngine()
    
    frame_count = 0
    recognized_name = "Scanning..."
    box_color = (245, 158, 11) # Yellow default
    
    try:
        while True:
            # Check thresholds
            threshold = float(db.get_setting("confidence_threshold", "0.383"))
            
            success, frame = cap.read()
            if not success:
                break
                
            frame = cv2.flip(frame, 1) # Mirror flip
            student_list = db.get_enrolled_students()
            
            faces = engine.detect_faces(frame)
            if faces is not None:
                for face in faces:
                    box = face[:4].astype(int)
                    landmarks = face[4:14].astype(int)
                    
                    # Draw landmarks
                    for l in range(5):
                        cv2.circle(frame, (landmarks[2*l], landmarks[2*l+1]), 2, (16, 185, 129), -1)
                        
                    # Face matching throttled
                    if frame_count % 10 == 0:
                        query_emb = engine.extract_embedding(frame, face)
                        if query_emb is not None:
                            match, score = engine.match_face(query_emb, student_list, threshold=threshold)
                            if match:
                                student_id = match['student_id']
                                name = match['name']
                                
                                success_log, msg = db.log_attendance(student_id, method="Face")
                                if success_log:
                                    if "check-out" in msg.lower():
                                        recognized_name = f"{name} (Out)"
                                        box_color = (20, 184, 166) # Cyan checkout
                                    else:
                                        recognized_name = f"{name} (In)"
                                        box_color = (16, 185, 129) # Green present
                                else:
                                    recognized_name = f"{name} (Logged)"
                                    box_color = (31, 106, 165) # Blue already marked
                            else:
                                recognized_name = "Unknown Profile"
                                box_color = (239, 68, 68) # Red alert
                                
                    cv2.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), box_color, 2)
                    cv2.putText(frame, recognized_name, (box[0], box[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)
                    
            frame_count += 1
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.03)
            
    finally:
        camera_manager.stop_stream()

def gen_video_frames_enroll():
    cap = camera_manager.start_stream()
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
                
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Draw facial crop guides
            cv2.rectangle(frame, (int(w*0.32), int(h*0.2)), (int(w*0.68), int(h*0.8)), (255, 255, 255), 1)
            cv2.putText(frame, "Align Face Here", (int(w*0.32), int(h*0.2) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.03)
    finally:
        camera_manager.stop_stream()

# ---------- Security Authentication ----------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        
        row = db.get_account_by_username(username)
        if row and check_password_hash(row['password_hash'], password):
            session.clear()
            login_user(Account(row))
            flash("Welcome to the Attendance Management System!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password credentials.", "error")
            
    return render_template("login.html")

@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("Successfully signed out.", "info")
    return redirect(url_for("login"))

# ---------- Dashboard View ----------
@app.route("/dashboard")
@app.route("/")
@login_required
def dashboard():
    db.init_db() # Ensure tables loaded
    
    students = db.get_enrolled_students()
    logs_today = db.get_attendance_logs(date_filter=datetime.now().strftime("%Y-%m-%d"))
    
    # Calculate daily statistics
    total_enrolled = len(students)
    present_count = sum(1 for log in logs_today if log['status'] == 'Present')
    late_count = sum(1 for l in logs_today if l['status'] == 'Late')
    absent_count = max(0, total_enrolled - present_count - late_count)
    
    stats = {
        'total_enrolled': total_enrolled,
        'present_count': present_count,
        'late_count': late_count,
        'absent_count': absent_count
    }
    
    # Compute line-chart timeline counts (last 7 active days)
    conn = db.get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT date FROM attendance ORDER BY date DESC LIMIT 7")
    active_dates = [row['date'] for row in cursor.fetchall()][::-1]
    
    trend_counts = []
    for d in active_dates:
        cursor.execute("SELECT COUNT(*) FROM attendance WHERE date = ? AND status != 'Absent'", (d,))
        trend_counts.append(cursor.fetchone()[0] or 0)
    conn.close()
    
    trend_data = {
        'dates': active_dates,
        'counts': trend_counts
    }
    
    return render_template("dashboard.html", active_page="dashboard", stats=stats, logs=logs_today[:5], trend_data=trend_data)

@app.route("/dashboard_stats_json")
@login_required
def dashboard_stats_json():
    students = db.get_enrolled_students()
    logs_today = db.get_attendance_logs(date_filter=datetime.now().strftime("%Y-%m-%d"))
    present_today = sum(1 for log in logs_today if log["status"] in {"Present", "Late"})
    return jsonify({
        'success': True,
        'stats': {
            'total_enrolled': len(students),
            'present_today': present_today
        }
    })

# ---------- Live Scanner View ----------
@app.route("/scanner")
@login_required
def scanner():
    students = db.get_enrolled_students()
    logs_today = db.get_attendance_logs(date_filter=datetime.now().strftime("%Y-%m-%d"))
    present_today = sum(1 for log in logs_today if log["status"] in {"Present", "Late"})
    return render_template(
        "scanner.html",
        active_page="scanner",
        total_enrolled=len(students),
        present_today=present_today,
        voice_enabled=app.config["ENABLE_VOICE_FEATURES"],
    )

@app.route("/video_feed")
@login_required
def video_feed():
    return Response(gen_video_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/stop_camera", methods=["POST"])
@login_required
def stop_camera():
    camera_manager.stop_stream()
    return jsonify({'success': True})

@app.route("/video_feed_enroll")
@login_required
def video_feed_enroll():
    return Response(gen_video_frames_enroll(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/stop_camera_enroll", methods=["POST"])
@login_required
def stop_camera_enroll():
    camera_manager.stop_stream()
    return jsonify({'success': True})

# ---------- Enroll / Roster Registrations ----------
@app.route("/register")
@login_required
def register():
    return render_template(
        "register.html",
        active_page="register",
        voice_enabled=app.config["ENABLE_VOICE_FEATURES"],
    )

@app.route("/enroll_student_route", methods=["POST"])
@login_required
def enroll_student_route():
    student_id = request.form.get("student_id", "").strip()
    name = request.form.get("name", "").strip()
    dept = request.form.get("department", "").strip()
    append = request.form.get("append_biometrics") == "true"
    rfid_tag = request.form.get("rfid_tag", "").strip()
    
    if not student_id or not name:
        flash("Demographics name and ID are required.", "error")
        return redirect(url_for("register"))
    if not valid_student_id(student_id) or len(name) > 120 or len(dept) > 120:
        flash("Enter a valid student ID and shorter demographic values.", "error")
        return redirect(url_for("register"))
        
    gallery_file = request.files.get("gallery_file")
    
    if gallery_file and gallery_file.filename != '':
        import tempfile
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=TEMP_VOICE_DIR, suffix=".upload", delete=False) as temp_file:
                temp_path = temp_file.name
                gallery_file.save(temp_file)

            img = cv2.imread(temp_path)
            if img is None:
                flash("The uploaded image is invalid or corrupted.", "error")
                return redirect(url_for("register"))

            max_dim = 1200
            h, w = img.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)))

            engine = FaceEngine()
            faces = engine.detect_faces(img)
            if faces is None or len(faces) != 1:
                flash("The image must contain exactly one detectable face.", "error")
                return redirect(url_for("register"))

            emb = engine.extract_embedding(img, faces[0])
            if emb is None:
                flash("Face alignment or feature extraction failed. Try a clearer image.", "error")
                return redirect(url_for("register"))

            db.enroll_student(student_id, name, dept, emb, append=append)
            if rfid_tag:
                success_rfid, msg_rfid = db.link_rfid_tag(student_id, rfid_tag)
                if not success_rfid:
                    flash(f"Profile saved but RFID linking failed: {msg_rfid}", "warning")
            flash(f"Successfully registered student {name} using gallery upload.", "success")
            return redirect(url_for("people"))
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        
    flash("Please select a photo file or use the live camera to enroll the student.", "error")
    return redirect(url_for("register"))

@app.route("/capture_and_enroll_webcam", methods=["POST"])
@login_required
def capture_and_enroll_webcam():
    data = json_payload()
    student_id = payload_text(data, "student_id")
    name = payload_text(data, "name")
    dept = payload_text(data, "department")
    append = data.get("append") is True
    rfid_tag = payload_text(data, "rfid_tag")
    image_data = data.get("image_data")
    
    if not valid_student_id(student_id) or not name or len(name) > 120 or not dept or len(dept) > 120:
        return jsonify({'success': False, 'message': 'Student ID, name, and department are required.'}), 400

    if image_data:
        import base64
        import numpy as np
        try:
            if not isinstance(image_data, str):
                raise ValueError("Image data must be a string.")
            if len(image_data) > 4_500_000:
                return jsonify({'success': False, 'message': 'Image exceeds the 4.5 MB upload limit.'}), 413
            if "," in image_data:
                image_data = image_data.split(",")[1]
            img_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({'success': False, 'message': 'Decoded image is empty.'})
        except Exception as e:
            return jsonify({'success': False, 'message': f'Base64 decoding failed: {e}'})
    else:
        cap = camera_manager.start_stream()
        success, frame = cap.read()
        camera_manager.stop_stream()
        
        if not success or frame is None:
            return jsonify({'success': False, 'message': 'Webcam snapshot device capture failed.'})
            
        frame = cv2.flip(frame, 1)
    engine = FaceEngine()
    
    faces = engine.detect_faces(frame)
    if faces is None or len(faces) != 1:
        return jsonify({'success': False, 'message': 'Exactly one face must be visible in the camera viewport.'}), 400
        
    emb = engine.extract_embedding(frame, faces[0])
    
    if emb is None:
        return jsonify({'success': False, 'message': 'SFace failed to compute embeddings.'})
        
    db.enroll_student(student_id, name, dept, emb, append=append)
    
    if rfid_tag:
        db.link_rfid_tag(student_id, rfid_tag)
        
    return jsonify({'success': True, 'message': f'Success: Profile for {name} registered via webcam!'})

# ---------- Voice Enrollment Modal Actions ----------
@app.route("/voice_enroll_sample", methods=["POST"])
@login_required
def voice_enroll_sample():
    if not app.config["ENABLE_VOICE_FEATURES"]:
        return jsonify({'success': False, 'message': 'Voice features are disabled by the administrator.'}), 503
    data = json_payload()
    student_id = payload_text(data, "student_id")
    try:
        num = int(data.get("sample_num", 1))
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Sample number must be 1, 2, or 3.'}), 400
    if not valid_student_id(student_id) or num not in {1, 2, 3}:
        return jsonify({'success': False, 'message': 'Invalid student ID or sample number.'}), 400
    if not any(
        student["student_id"] == student_id for student in db.get_enrolled_students()
    ):
        return jsonify({'success': False, 'message': 'Student is not enrolled.'}), 404
    
    # Save temporary file path
    filename = os.path.join(TEMP_VOICE_DIR, f"{student_id}_sample_{num}.wav")
    
    # Record 3 seconds
    success = voice.record_audio(duration=3.0, filename=filename)
    if success:
        return jsonify({'success': True})
    else:
        return jsonify({'success': False, 'message': 'Failed to access host microphone device.'})

@app.route("/voice_enroll_compile", methods=["POST"])
@login_required
def voice_enroll_compile():
    if not app.config["ENABLE_VOICE_FEATURES"]:
        return jsonify({'success': False, 'message': 'Voice features are disabled by the administrator.'}), 503
    data = json_payload()
    student_id = payload_text(data, "student_id")
    if not valid_student_id(student_id):
        return jsonify({'success': False, 'message': 'Invalid student ID.'}), 400
    
    samples = [
        os.path.join(TEMP_VOICE_DIR, f"{student_id}_sample_1.wav"),
        os.path.join(TEMP_VOICE_DIR, f"{student_id}_sample_2.wav"),
        os.path.join(TEMP_VOICE_DIR, f"{student_id}_sample_3.wav")
    ]
    
    # Compile
    success, msg = voice.enroll_student_voice(student_id, samples)
    
    # Wipe temp wav files
    for s in samples:
        if os.path.exists(s):
            os.remove(s)
            
    if success:
        db.set_voice_enrolled(student_id, 1)
        return jsonify({'success': True})
    else:
        return jsonify({'success': False, 'message': msg})

# ---------- Multi-Modal Feeds (Scanner) ----------
@app.route("/voice_feed", methods=["POST"])
@login_required
def voice_feed():
    if not app.config["ENABLE_VOICE_FEATURES"]:
        return jsonify({'success': False, 'message': 'Voice features are disabled by the administrator.'}), 503
    # 1. Record query voice sample from default host microphone
    query_wav = os.path.join(TEMP_VOICE_DIR, "query_voice.wav")
    success_rec = voice.record_audio(duration=3.0, filename=query_wav)
    
    if not success_rec:
        return jsonify({'success': False, 'message': 'Could not open microphone recording device.'})
        
    # 2. Transcribe spoken text
    transcription = voice.transcribe_audio(query_wav)
    if not transcription:
        if os.path.exists(query_wav):
            os.remove(query_wav)
        return jsonify({'success': False, 'message': 'Could not transcribe speech. Please speak louder.'})
        
    # Search student by transcription (spoken ID or fuzzy name)
    clean_query = transcription.strip().lower().replace("-", "").replace(" ", "")
    students = db.get_enrolled_students()
    matched_student = None
    
    for s in students:
        s_id = s['student_id'].lower().replace("-", "").replace(" ", "")
        s_name = s['name'].lower().replace(" ", "")
        
        # Check matching rolls/names
        if clean_query == s_id or clean_query in s_id or clean_query in s_name or s_name in clean_query:
            matched_student = s
            break
            
    if not matched_student:
        if os.path.exists(query_wav):
            os.remove(query_wav)
        return jsonify({'success': False, 'message': f"Matched speech: '{transcription}', but found no student profile matching in database."})
        
    student_id = matched_student['student_id']
    name = matched_student['name']
    
    # 3. Check voice enrolled status
    if not matched_student['voice_enrolled']:
        if os.path.exists(query_wav):
            os.remove(query_wav)
        return jsonify({'success': False, 'message': f"Student {name} found, but has not set up a biometric Voiceprint profile."})
        
    # 4. Verify speaker voiceprint acoustics (MFCC Cosine Match)
    threshold = float(db.get_setting("voice_threshold", "0.70"))
    verified, score = voice.verify_voice(student_id, query_wav, threshold=threshold)
    
    if os.path.exists(query_wav):
        os.remove(query_wav)
        
    if verified:
        success_log, msg = db.log_attendance(student_id, method="Voice")
        return jsonify({'success': success_log, 'message': f"Authenticated Speaker {name} ({score:.2f}) -> {msg}"})
    else:
        return jsonify({'success': False, 'message': f"Biometric voiceprint verification failed for {name} (Similarity: {score:.2f}, Cutoff is {threshold})."})

@app.route("/rfid_feed", methods=["POST"])
@login_required
def rfid_feed():
    data = json_payload()
    tag = payload_text(data, "rfid_tag")
    action = payload_text(data, "action") or "check-in"
    
    if not tag:
        return jsonify({'success': False, 'message': 'Missing Card tag serial.'})
    if action not in {"check-in", "check-out"}:
        return jsonify({'success': False, 'message': 'Unsupported attendance action.'}), 400
        
    student = db.get_student_by_rfid(tag)
    if not student:
        return jsonify({'success': False, 'message': f"RFID card code '{tag}' is not registered to any student roster."})
        
    student_id = student['student_id']
    name = student['name']
    
    if action == "check-out":
        success_log, msg = db.log_checkout(student_id)
    else:
        success_log, msg = db.log_attendance(student_id, method="RFID")
    return jsonify({'success': success_log, 'message': f"RFID Card read: {name} -> {msg}"})

# ---------- Roster Directory Details ----------
@app.route("/people")
@login_required
def people():
    students = db.get_enrolled_students()
    return render_template("people.html", active_page="people", students=students)

@app.route("/student_profile_details/<student_id>")
@login_required
def student_profile_details(student_id):
    students = db.get_enrolled_students()
    student = next((s for s in students if s['student_id'] == student_id), None)
    
    if not student:
        return jsonify({'success': False})
        
    # Build clean serializable student dict
    student_dict = {
        'student_id': student['student_id'],
        'name': student['name'],
        'department': student['department'],
        'enroll_date': student['enroll_date'],
        'rfid_tag': student['rfid_tag'],
        'voice_enrolled': student['voice_enrolled']
    }
    
    stats = db.get_student_stats(student_id)
    return jsonify({'success': True, 'student': student_dict, 'stats': stats})

@app.route("/link_rfid", methods=["POST"])
@login_required
def link_rfid():
    data = json_payload()
    student_id = payload_text(data, "student_id")
    tag = payload_text(data, "rfid_tag")
    if not valid_student_id(student_id):
        return jsonify({'success': False, 'message': 'Invalid student ID.'}), 400
    
    success, msg = db.link_rfid_tag(student_id, tag)
    return jsonify({'success': success, 'message': msg})

@app.route("/manual_override", methods=["POST"])
@login_required
def manual_override():
    data = json_payload()
    student_id = payload_text(data, "student_id")
    date_str = payload_text(data, "date")
    status = payload_text(data, "status")
    if not valid_student_id(student_id):
        return jsonify({'success': False, 'message': 'Invalid student ID.'}), 400
    
    success, msg = db.manual_attendance_override(student_id, date_str, status)
    return jsonify({'success': success, 'message': msg})

@app.route("/delete_student/<student_id>", methods=["POST"])
@login_required
def delete_student(student_id):
    if not valid_student_id(student_id):
        abort(400, description="Invalid student ID.")
    # Erase voiceprint .npy file if any
    vp_path = os.path.join(voice.get_default_voiceprints_dir(), f"{student_id}.npy")
    if os.path.exists(vp_path):
        os.remove(vp_path)
        
    db.delete_student(student_id)
    return jsonify({'success': True, 'message': f'Student profile {student_id} permanently erased.'})

# ---------- Logs Search & Reports ----------
@app.route("/logs")
@login_required
def logs():
    selected_date = request.args.get("date", "").strip()
    logs = db.get_attendance_logs(date_filter=selected_date or None)
    return render_template("logs.html", active_page="logs", logs=logs, selected_date=selected_date)

@app.route("/export_logs")
@login_required
def export_logs():
    fmt = request.args.get("format", "csv")
    date_filter = request.args.get("date", "").strip()
    
    logs = db.get_attendance_logs(date_filter=date_filter or None)
    if not logs:
        flash("No attendance logs found to export.", "warning")
        return redirect(url_for("logs"))
        
    df = pd.DataFrame(logs)
    # Re-order and select clean columns
    df = df[['date', 'student_id', 'name', 'department', 'check_in', 'check_out', 'method', 'status']]
    df.columns = ['Date', 'Student ID', 'Full Name', 'Department', 'Check-In', 'Check-Out', 'Scan Method', 'Status']
    
    if fmt == 'excel':
        # Style sheet export
        filename = f"attendance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        filepath = os.path.join(TEMP_VOICE_DIR, filename)
        
        # Save Excel with styled headers
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Logs')
            
        # Return sheet binary
        with open(filepath, 'rb') as f:
            data_bytes = f.read()
        os.remove(filepath)
        
        return Response(
            data_bytes,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-disposition": f"attachment; filename={filename}"}
        )
    else:
        # Export standard CSV file
        filename = f"attendance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        csv_buffer = df.to_csv(index=False)
        return Response(
            csv_buffer,
            mimetype="text/csv",
            headers={"Content-disposition": f"attachment; filename={filename}"}
        )

# ---------- System Configuration Settings ----------
@app.route("/settings")
@login_required
def settings():
    settings_dict = {
        'late_cutoff_time': db.get_setting("late_cutoff_time", "09:30"),
        'confidence_threshold': db.get_setting("confidence_threshold", "0.383"),
        'voice_threshold': db.get_setting("voice_threshold", "0.70")
    }
    return render_template("settings.html", active_page="settings", settings=settings_dict)

@app.route("/save_settings", methods=["POST"])
@login_required
def save_settings():
    late_time = request.form.get("late_cutoff_time", "09:30").strip()
    face_thresh = request.form.get("confidence_threshold", "0.383").strip()
    voice_thresh = request.form.get("voice_threshold", "0.70").strip()
    try:
        datetime.strptime(late_time, "%H:%M")
        face_value = float(face_thresh)
        voice_value = float(voice_thresh)
    except ValueError:
        flash("Settings contain an invalid time or threshold.", "error")
        return redirect(url_for("settings"))
    if not 0.1 <= face_value <= 0.9 or not 0.4 <= voice_value <= 0.95:
        flash("Recognition thresholds are outside their allowed ranges.", "error")
        return redirect(url_for("settings"))

    db.set_setting("late_cutoff_time", late_time)
    db.set_setting("confidence_threshold", f"{face_value:.2f}")
    db.set_setting("voice_threshold", f"{voice_value:.2f}")
    
    flash("System configuration parameters saved successfully.", "success")
    return redirect(url_for("settings"))

@app.route("/wipe_attendance_data", methods=["POST"])
@login_required
def wipe_attendance_data():
    conn = db.get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM attendance")
    conn.commit()
    conn.close()
    flash("All historic attendance check-in records have been wiped.", "info")
    return redirect(url_for("settings"))

@app.route("/wipe_system_database", methods=["POST"])
@login_required
def wipe_system_database():
    # Wipe voiceprints folder
    vp_dir = voice.get_default_voiceprints_dir()
    if os.path.exists(vp_dir):
        shutil.rmtree(vp_dir)
    os.makedirs(vp_dir, exist_ok=True)
    
    # Delete database file
    db_path = db.get_default_db_path()
    if os.path.exists(db_path):
        os.remove(db_path)
        
    db.init_db() # Re-initialize SQLite schemas
    
    # Log out session
    logout_user()
    flash("Factory Reset: Database completely wiped and re-initialized.", "info")
    return redirect(url_for("login"))

if __name__ == "__main__":
    db.init_db()
    port = int(os.environ.get("PORT", 5000))
    print("--------------------------------------------------")
    print("Initializing Multi-Modal Flask Web Attendance...")
    print(f"Access locally at http://127.0.0.1:{port}")
    print("--------------------------------------------------")
    app.run(host="0.0.0.0", port=port, debug=False)
