import os
import re
import secrets
import tempfile
import unittest

_test_data = tempfile.TemporaryDirectory()
os.environ["ATTENDANCE_DB_PATH"] = os.path.join(_test_data.name, "web-test.db")
os.environ["SECRET_KEY"] = f"test-{secrets.token_hex(32)}"
os.environ["APP_ENV"] = "development"

from app import app
from src import database as db


def extract_csrf_token(response):
    match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
    if not match:
        raise AssertionError("Rendered form did not contain a CSRF token.")
    return match.group(1).decode()


class AppSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init_db()
        created, message = db.create_admin_account(
            "test-admin",
            "correct-horse-battery-2026",
        )
        if not created:
            raise RuntimeError(message)
        app.config["TESTING"] = True

    def setUp(self):
        self.client = app.test_client()

    def login(self):
        page = self.client.get("/login")
        token = extract_csrf_token(page)
        response = self.client.post(
            "/login",
            data={
                "username": "test-admin",
                "password": "correct-horse-battery-2026",
                "csrf_token": token,
            },
        )
        self.assertEqual(response.status_code, 302)

    def test_login_requires_csrf_token(self):
        response = self.client.post(
            "/login",
            data={
                "username": "test-admin",
                "password": "correct-horse-battery-2026",
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_login_uses_hardened_cookie_and_logout_is_post_only(self):
        page = self.client.get("/login")
        token = extract_csrf_token(page)
        response = self.client.post(
            "/login",
            data={
                "username": "test-admin",
                "password": "correct-horse-battery-2026",
                "csrf_token": token,
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("HttpOnly", response.headers["Set-Cookie"])
        self.assertIn("SameSite=Lax", response.headers["Set-Cookie"])
        self.assertEqual(self.client.get("/logout").status_code, 405)

        dashboard = self.client.get("/dashboard")
        self.assertEqual(dashboard.status_code, 200)
        logout_token = extract_csrf_token(dashboard)
        self.assertEqual(
            self.client.post("/logout", headers={"X-CSRF-Token": logout_token}).status_code,
            302,
        )

    def test_external_voice_processing_is_disabled_by_default(self):
        self.login()
        dashboard = self.client.get("/dashboard")
        token = extract_csrf_token(dashboard)
        response = self.client.post("/voice_feed", headers={"X-CSRF-Token": token})
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json["success"])


if __name__ == "__main__":
    unittest.main()
