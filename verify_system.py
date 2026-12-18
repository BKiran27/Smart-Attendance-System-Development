# verify_system.py
import sys
import os
import numpy as np
from scipy.io import wavfile
from werkzeug.security import check_password_hash

# Set path resolution
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.database as db
from src.face_engine import FaceEngine
import src.voice_engine as voice

def generate_dummy_wav(filename, duration=1.0, fs=16000, frequency=440):
    """
    Generates a dummy sine-wave WAV audio file for acoustic testing.
    """
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    # 16-bit PCM signal
    signal = (np.sin(2 * np.pi * frequency * t) * 32767).astype(np.int16)
    wavfile.write(filename, fs, signal)

def run_tests():
    print("==================================================")
    print("RUNNING AUTOMATED SYSTEM VERIFICATION TESTS")
    print("==================================================")
    
    db_path = "test_attendance.db"
    
    # Clean up previous test files if any
    if os.path.exists(db_path):
        os.remove(db_path)
        
    try:
        # 1. Initialize DB & Admin Session check
        print("[1/7] Initializing database & Admin credentials...")
        db.init_db(db_path=db_path)
        created, msg = db.create_admin_account("admin", "TestPass123!", db_path=db_path)
        assert created, f"Admin account creation failed: {msg}"
        admin = db.get_account_by_username("admin", db_path=db_path)
        assert admin is not None, "Admin account was not seeded"
        assert check_password_hash(admin['password_hash'], "TestPass123!"), "Password hash verification failed"
        print(" -> Success: SQLite tables created and admin credentials verified.")
        
        # 2. Multi-Sample Face Enrollment
        print("[2/7] Enrolling student face embeddings...")
        mock_id = "TEST-CS-101"
        mock_name = "Alice Web"
        mock_dept = "Computer Science"
        
        rng = np.random.default_rng(seed=42)
        mock_emb1 = rng.standard_normal(128, dtype=np.float32)
        mock_emb1 /= np.linalg.norm(mock_emb1)
        mock_emb2 = rng.standard_normal(128, dtype=np.float32)
        mock_emb2 /= np.linalg.norm(mock_emb2)
        
        # Overwrite sample 1
        db.enroll_student(mock_id, mock_name, mock_dept, mock_emb1, append=False, db_path=db_path)
        # Append sample 2
        db.enroll_student(mock_id, mock_name, mock_dept, mock_emb2, append=True, db_path=db_path)
        
        students = db.get_enrolled_students(db_path=db_path)
        assert len(students) == 1, "Enrolled students count should be 1"
        assert students[0]['student_id'] == mock_id, "ID doesn't match"
        assert students[0]['embedding'].shape == (2, 128), "Multi-sample shape error"
        print(" -> Success: Student enrolled with multiple face samples.")
        
        # 3. RFID Card Tag Pairing
        print("[3/7] Testing RFID tag mapping...")
        rfid_tag = "CARD_778899"
        success_link, msg_link = db.link_rfid_tag(mock_id, rfid_tag, db_path=db_path)
        assert success_link is True, f"Failed linking RFID: {msg_link}"
        
        # RFID Lookup
        student_by_rfid = db.get_student_by_rfid(rfid_tag, db_path=db_path)
        assert student_by_rfid is not None, "Could not fetch student by RFID card"
        assert student_by_rfid['student_id'] == mock_id, "Fetched incorrect student"
        
        # Unique mapping integrity block check
        # Enroll a second student and try to map same tag
        db.enroll_student("TEST-CS-102", "Bob Second", "Computer Science", mock_emb1, append=False, db_path=db_path)
        success_dup, msg_dup = db.link_rfid_tag("TEST-CS-102", rfid_tag, db_path=db_path)
        assert success_dup is False, "Allowed duplicate RFID tag mapping! Integrity error."
        print(f" -> Success: Card pairing and duplicate block OK (Blocked: '{msg_dup}')")
        
        # 4. Check-In & Check-Out Logic
        print("[4/7] Testing 1st scan Check-in and 2nd scan Check-out...")
        # Check-in scan (RFID)
        success_in, msg_in = db.log_attendance(mock_id, method="RFID", db_path=db_path)
        assert success_in is True, f"Failed Check-In scan: {msg_in}"
        print(f"    Check-In log: {msg_in}")
        
        # Check-out scan (Face)
        success_out, msg_out = db.log_attendance(mock_id, method="Face", db_path=db_path)
        assert success_out is True, f"Failed Check-Out scan: {msg_out}"
        print(f"    Check-Out log: {msg_out}")
        
        # 3rd scan (Voice) should fail (already checked-out)
        success_full, msg_full = db.log_attendance(mock_id, method="Voice", db_path=db_path)
        assert success_full is False, "Allowed check-in after check-out complete!"
        print(f"    Cooldown block: {msg_full}")
        
        # Verify columns in SQLite
        logs = db.get_attendance_logs(db_path=db_path)
        assert len(logs) == 1, "There should be exactly 1 row for today"
        assert logs[0]['check_in'] is not None, "Check-in time missing"
        assert logs[0]['check_out'] is not None, "Check-out time missing"
        print(" -> Success: 1st check-in, 2nd check-out updates columns correctly.")
        
        # 5. Voiceprint enrollment & Acoustic verification
        print("[5/7] Testing Voice FFT feature extraction and matching...")
        # Create 3 dummy audio recordings
        w1, w2, w3 = "test_s1.wav", "test_s2.wav", "test_s3.wav"
        generate_dummy_wav(w1, frequency=440)
        generate_dummy_wav(w2, frequency=440)
        generate_dummy_wav(w3, frequency=445) # Slight pitch change
        
        # Compile voiceprint template
        success_voice, vp_path = voice.enroll_student_voice(mock_id, [w1, w2, w3])
        assert success_voice is True, f"Voice enrollment compilation failed: {vp_path}"
        assert os.path.exists(vp_path), "Voiceprint .npy file was not created"
        
        # Test Speaker Cosine Verification
        # Query same pitch: Should match
        verified_match, score_match = voice.verify_voice(mock_id, w1, threshold=0.70)
        assert verified_match is True, f"Failed voice match. Score: {score_match:.4f}"
        
        # Query different pitch (e.g. noise or different speaker): Should reject
        w_noise = "test_noise.wav"
        generate_dummy_wav(w_noise, frequency=1200) # High pitch noise
        verified_reject, score_reject = voice.verify_voice(mock_id, w_noise, threshold=0.70)
        assert verified_reject is False, f"Allowed voice match on noise! Score: {score_reject:.4f}"
        
        # Clean temp wav files
        for f in [w1, w2, w3, w_noise]:
            if os.path.exists(f):
                os.remove(f)
                
        # Clean voiceprint .npy template
        if os.path.exists(vp_path):
            os.remove(vp_path)
            
        print(f" -> Success: Voiceprint compiled and verified (Match: {score_match:.4f}, Reject: {score_reject:.4f}).")
        
        # 6. Manual Overrides & Non-Absent Statistics
        print("[6/7] Testing Manual Override statistics calculation...")
        # Current stats
        stats = db.get_student_stats(mock_id, db_path=db_path)
        # Total active days should be 1
        assert stats['total_days'] == 1, f"Incorrect active days: {stats['total_days']}"
        assert stats['attended_days'] == 1, f"Incorrect attended days: {stats['attended_days']}"
        
        # Manual override: Mark as Absent on a past date
        success_override, msg_override = db.manual_attendance_override(mock_id, "2026-07-10", "Absent", db_path=db_path)
        assert success_override is True, f"Failed Manual Override: {msg_override}"
        
        # Re-check stats
        stats_new = db.get_student_stats(mock_id, db_path=db_path)
        # Active days should now be 2
        assert stats_new['total_days'] == 2, f"Total days error: {stats_new['total_days']}"
        # Attended days should remain 1 (excluding 'Absent' status override)
        assert stats_new['attended_days'] == 1, f"Attended days error: {stats_new['attended_days']}"
        assert abs(stats_new['attendance_rate'] - 50.0) < 0.1, f"Incorrect rate: {stats_new['attendance_rate']}"
        print(" -> Success: Attendance override updates logs and ignores 'Absent' in rates.")
        
        # 7. Purge Profiles (Right-To-Erasure cascade)
        print("[7/7] Testing Cascade Delete Wipes...")
        db.delete_student(mock_id, db_path=db_path)
        
        students_after = db.get_enrolled_students(db_path=db_path)
        # Remaining student count should be 1 (Bob Second TEST-CS-102)
        assert len(students_after) == 1, f"Student count error: {len(students_after)}"
        
        logs_after = db.get_attendance_logs(db_path=db_path)
        # Roster TEST-CS-101 logs should be cascading deleted
        assert len(logs_after) == 0, f"Cascading delete failed. Leftover logs: {len(logs_after)}"
        print(" -> Success: Profile and child logs cascade purged correctly on delete.")
        
        print("==================================================")
        print("ALL AUTOMATED TESTS PASSED SUCCESSFULLY!")
        print("==================================================")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILURE: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        # Cleanup test DB
        if os.path.exists(db_path):
            os.remove(db_path)

if __name__ == "__main__":
    run_tests()
