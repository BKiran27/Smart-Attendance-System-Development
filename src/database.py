import os
import sqlite3
import numpy as np
from datetime import datetime
from werkzeug.security import generate_password_hash

def get_default_db_path():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, "attendance.db")

def init_db(db_path=None):
    if db_path is None:
        db_path = get_default_db_path()
        
    conn = sqlite3.connect(db_path)
    # Enable dict factory for named columns lookup
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Run Schema Migrations for existing databases
    # Check if students table exists and run migrations if columns are missing
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='students'")
    if cursor.fetchone():
        cursor.execute("PRAGMA table_info(students)")
        student_cols = [row['name'] for row in cursor.fetchall()]
        if 'rfid_tag' not in student_cols:
            cursor.execute("ALTER TABLE students ADD COLUMN rfid_tag TEXT")
        if 'voice_enrolled' not in student_cols:
            cursor.execute("ALTER TABLE students ADD COLUMN voice_enrolled INTEGER DEFAULT 0")
            
    # Check if attendance table exists and has old 'timestamp' column - drop to rebuild
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='attendance'")
    if cursor.fetchone():
        cursor.execute("PRAGMA table_info(attendance)")
        attendance_cols = [row['name'] for row in cursor.fetchall()]
        if 'timestamp' in attendance_cols:
            cursor.execute("DROP TABLE attendance")

    # 1. Create students table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            enroll_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            face_embedding BLOB NOT NULL,
            rfid_tag TEXT UNIQUE,
            voice_enrolled INTEGER DEFAULT 0
        )
    """)
    
    # 2. Create attendance table (Check-in / Check-out)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            date TEXT NOT NULL,
            check_in TEXT,
            check_out TEXT,
            method TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Present',
            FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE,
            UNIQUE(student_id, date)
        )
    """)
    
    # 3. Create admin accounts table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
    """)
    
    # 4. Create settings table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    
    # Seed default settings
    cursor.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('late_cutoff_time', '09:30')")
    cursor.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('confidence_threshold', '0.383')")
    
    # Seed default administrator account if none exists
    cursor.execute("SELECT id FROM accounts WHERE username = 'admin'")
    if not cursor.fetchone():
        hashed_password = generate_password_hash("admin123")
        cursor.execute("INSERT INTO accounts (username, password_hash) VALUES ('admin', ?)", (hashed_password,))
        
    conn.commit()
    conn.close()

def get_connection(db_path=None):
    if db_path is None:
        db_path = get_default_db_path()
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

# ---------- Admin Account Operations ----------
def get_account_by_username(username, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM accounts WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    return row

def get_account_by_id(account_id, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM accounts WHERE id = ?", (account_id,))
    row = cursor.fetchone()
    conn.close()
    return row

# ---------- Settings Operations ----------
def get_setting(key, default_value, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    return row['value'] if row else default_value

def set_setting(key, value, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))
    conn.commit()
    conn.close()

# ---------- Student Operations ----------
def enroll_student(student_id, name, department, embedding, append=False, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    
    student_id = student_id.strip()
    new_emb = np.array(embedding, dtype=np.float32).reshape(1, 128)
    
    if append:
        cursor.execute("SELECT face_embedding FROM students WHERE student_id = ?", (student_id,))
        row = cursor.fetchone()
        if row:
            old_emb = np.frombuffer(row['face_embedding'], dtype=np.float32).reshape(-1, 128)
            combined = np.vstack([old_emb, new_emb])
            if len(combined) > 5:
                combined = combined[-5:]
            embedding_bytes = combined.tobytes()
        else:
            embedding_bytes = new_emb.tobytes()
    else:
        embedding_bytes = new_emb.tobytes()
        
    cursor.execute("""
        INSERT INTO students (student_id, name, department, enroll_date, face_embedding, voice_enrolled)
        VALUES (?, ?, ?, datetime('now', 'localtime'), ?, 0)
        ON CONFLICT(student_id) DO UPDATE SET
            name = excluded.name,
            department = excluded.department,
            face_embedding = excluded.face_embedding
    """, (student_id, name.strip(), department.strip(), embedding_bytes))
    
    conn.commit()
    conn.close()

def delete_student(student_id, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON")
    cursor.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()

def link_rfid_tag(student_id, rfid_tag, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    rfid_tag_clean = rfid_tag.strip()
    if rfid_tag_clean:
        # Prevent mapping duplicate tag values
        cursor.execute("SELECT student_id FROM students WHERE rfid_tag = ? AND student_id != ?", (rfid_tag_clean, student_id))
        if cursor.fetchone():
            conn.close()
            return False, "Error: This RFID Tag is already mapped to another student!"
            
    try:
        cursor.execute("UPDATE students SET rfid_tag = ? WHERE student_id = ?", (rfid_tag_clean or None, student_id))
        conn.commit()
        success, msg = True, "RFID tag mapped successfully."
    except sqlite3.IntegrityError:
        success, msg = False, "Error: This RFID Tag is already mapped to another student!"
    conn.close()
    return success, msg

def set_voice_enrolled(student_id, voice_enrolled=1, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("UPDATE students SET voice_enrolled = ? WHERE student_id = ?", (voice_enrolled, student_id))
    conn.commit()
    conn.close()

def get_student_by_rfid(rfid_tag, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students WHERE rfid_tag = ?", (rfid_tag.strip(),))
    row = cursor.fetchone()
    conn.close()
    return row

def get_enrolled_students(db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students")
    rows = cursor.fetchall()
    
    students = []
    for r in rows:
        embedding = np.frombuffer(r['face_embedding'], dtype=np.float32).reshape(-1, 128)
        students.append({
            'student_id': r['student_id'],
            'name': r['name'],
            'department': r['department'],
            'enroll_date': r['enroll_date'],
            'embedding': embedding,
            'rfid_tag': r['rfid_tag'],
            'voice_enrolled': r['voice_enrolled']
        })
    conn.close()
    return students

# ---------- Attendance Operations ----------
def log_attendance(student_id, method, db_path=None):
    """
    1st scan -> check_in.
    2nd scan -> check_out.
    Double check cutoff time to determine if present or late.
    """
    conn = get_connection(db_path)
    cursor = conn.cursor()
    
    # Verify student exists
    cursor.execute("SELECT name FROM students WHERE student_id = ?", (student_id,))
    student = cursor.fetchone()
    if not student:
        conn.close()
        return False, "Student not enrolled"
        
    name = student['name']
    
    # Get current date & time local strings
    date_today = datetime.now().strftime("%Y-%m-%d")
    time_now = datetime.now().strftime("%H:%M:%S")
    
    # Check if there is already a record for today
    cursor.execute("SELECT * FROM attendance WHERE student_id = ? AND date = ?", (student_id, date_today))
    record = cursor.fetchone()
    
    if record:
        # Check-in already exists. Let's record check-out if not already set.
        if record['check_out']:
            conn.close()
            return False, f"Attendance complete. {name} checked in at {record['check_in']} and out at {record['check_out']} today."
            
        # Log check-out
        cursor.execute("UPDATE attendance SET check_out = ? WHERE id = ?", (time_now, record['id']))
        conn.commit()
        conn.close()
        return True, f"Check-Out Success: {name} checked out at {time_now}."
        
    else:
        # No check-in record yet. Register check-in!
        # Check late cutoff
        cutoff_time_str = get_setting("late_cutoff_time", "09:30", db_path)
        status = "Late" if time_now > f"{cutoff_time_str}:00" else "Present"
        
        cursor.execute("""
            INSERT INTO attendance (student_id, date, check_in, method, status)
            VALUES (?, ?, ?, ?, ?)
        """, (student_id, date_today, time_now, method, status))
        conn.commit()
        conn.close()
        return True, f"Check-In Success: {name} checked in at {time_now} (Status: {status})."

def manual_attendance_override(student_id, date_str, status, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    
    # Check if student exists
    cursor.execute("SELECT name FROM students WHERE student_id = ?", (student_id,))
    student = cursor.fetchone()
    if not student:
        conn.close()
        return False, "Student not enrolled"
        
    # Check if record already exists for this date
    cursor.execute("SELECT * FROM attendance WHERE student_id = ? AND date = ?", (student_id, date_str))
    record = cursor.fetchone()
    
    if record:
        cursor.execute("UPDATE attendance SET status = ? WHERE id = ?", (status, record['id']))
        msg = f"Updated status to {status} for {student['name']} on {date_str}"
    else:
        cursor.execute("""
            INSERT INTO attendance (student_id, date, check_in, method, status)
            VALUES (?, ?, '12:00:00', 'Manual', ?)
        """, (student_id, date_str, status))
        msg = f"Marked {student['name']} as {status} on {date_str} (Manual)"
        
    conn.commit()
    conn.close()
    return True, msg

def get_attendance_logs(date_filter=None, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    
    if date_filter:
        query = """
            SELECT a.id, a.student_id, s.name, s.department, a.date, a.check_in, a.check_out, a.method, a.status 
            FROM attendance a 
            JOIN students s ON a.student_id = s.student_id 
            WHERE a.date = ?
            ORDER BY a.date DESC, a.check_in DESC
        """
        cursor.execute(query, (date_filter,))
    else:
        query = """
            SELECT a.id, a.student_id, s.name, s.department, a.date, a.check_in, a.check_out, a.method, a.status 
            FROM attendance a 
            JOIN students s ON a.student_id = s.student_id 
            ORDER BY a.date DESC, a.check_in DESC
        """
        cursor.execute(query)
        
    rows = cursor.fetchall()
    conn.close()
    
    logs = []
    for r in rows:
        logs.append({
            'log_id': r['id'],
            'student_id': r['student_id'],
            'name': r['name'],
            'department': r['department'],
            'date': r['date'],
            'check_in': r['check_in'],
            'check_out': r['check_out'],
            'method': r['method'],
            'status': r['status']
        })
    return logs

def get_student_stats(student_id, db_path=None):
    conn = get_connection(db_path)
    cursor = conn.cursor()
    
    # Get total active class days
    cursor.execute("SELECT COUNT(DISTINCT date) FROM attendance")
    total_days = cursor.fetchone()[0] or 0
    
    # Get student's attended days (excluding 'Absent' override records)
    cursor.execute("SELECT COUNT(DISTINCT date) FROM attendance WHERE student_id = ? AND status != 'Absent'", (student_id,))
    attended_days = cursor.fetchone()[0] or 0
    
    # Get attendance history
    cursor.execute("""
        SELECT date, check_in, check_out, method, status 
        FROM attendance 
        WHERE student_id = ? 
        ORDER BY date DESC
    """, (student_id,))
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for r in rows:
        history.append({
            'date': r['date'],
            'check_in': r['check_in'],
            'check_out': r['check_out'],
            'method': r['method'],
            'status': r['status']
        })
        
    rate = (attended_days / total_days * 100.0) if total_days > 0 else 100.0
    
    return {
        'total_days': total_days,
        'attended_days': attended_days,
        'attendance_rate': rate,
        'history': history
    }
