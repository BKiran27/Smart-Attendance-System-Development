import os
import sqlite3
import tempfile
import unittest

import numpy as np
from werkzeug.security import check_password_hash

from src import database as db


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "attendance.db")
        db.init_db(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def enroll(self, student_id="STU-001"):
        db.enroll_student(
            student_id,
            "Test Student",
            "Computer Science",
            np.zeros(128, dtype=np.float32),
            db_path=self.db_path,
        )

    def test_attendance_scans_are_idempotent(self):
        self.enroll()

        checkout_without_checkin, _ = db.log_checkout("STU-001", self.db_path)
        first_result, _ = db.log_attendance("STU-001", "Face", self.db_path)
        duplicate_result, message = db.log_attendance("STU-001", "Face", self.db_path)
        checkout_result, _ = db.log_checkout("STU-001", self.db_path)
        duplicate_checkout, _ = db.log_checkout("STU-001", self.db_path)

        self.assertFalse(checkout_without_checkin)
        self.assertTrue(first_result)
        self.assertFalse(duplicate_result)
        self.assertIn("already has an attendance record", message)
        self.assertTrue(checkout_result)
        self.assertFalse(duplicate_checkout)
        logs = db.get_attendance_logs(db_path=self.db_path)
        self.assertEqual(len(logs), 1)
        self.assertIsNotNone(logs[0]["check_out"])

    def test_admin_requires_a_strong_password_and_no_default_account_is_seeded(self):
        self.assertIsNone(db.get_account_by_username("admin", self.db_path))

        created, _ = db.create_admin_account("admin", "short", self.db_path)
        self.assertFalse(created)
        created, _ = db.create_admin_account("admin", "strong-password-2026", self.db_path)
        self.assertTrue(created)

        account = db.get_account_by_username("admin", self.db_path)
        self.assertTrue(check_password_hash(account["password_hash"], "strong-password-2026"))

    def test_legacy_timestamp_attendance_is_migrated(self):
        legacy_path = os.path.join(self.temp_dir.name, "legacy.db")
        connection = sqlite3.connect(legacy_path)
        connection.execute("""
            CREATE TABLE students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                enroll_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                face_embedding BLOB NOT NULL
            )
        """)
        connection.execute(
            "INSERT INTO students (student_id, name, department, face_embedding) VALUES (?, ?, ?, ?)",
            ("STU-002", "Legacy Student", "Engineering", np.zeros(128, dtype=np.float32).tobytes()),
        )
        connection.execute("""
            CREATE TABLE attendance (
                id INTEGER PRIMARY KEY,
                student_id TEXT,
                timestamp TEXT,
                status TEXT
            )
        """)
        connection.execute(
            "INSERT INTO attendance (student_id, timestamp, status) VALUES (?, ?, ?)",
            ("STU-002", "2026-04-03 08:15:00", "Present"),
        )
        connection.commit()
        connection.close()

        db.init_db(legacy_path)

        logs = db.get_attendance_logs(db_path=legacy_path)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["date"], "2026-04-03")
        self.assertEqual(logs[0]["check_in"], "08:15:00")
        self.assertEqual(logs[0]["method"], "Legacy")


if __name__ == "__main__":
    unittest.main()
