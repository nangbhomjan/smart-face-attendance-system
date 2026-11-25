import asyncio
import datetime
import json
import os
import tempfile
import unittest
from http.cookies import SimpleCookie
from urllib.parse import urlencode

import database
import main
import models
import student_api


class APIClient:

    def __init__(self):
        self.cookie = ""

    def request(self, method, path, form=None):
        body = urlencode(form or {}).encode("utf-8")
        headers = [(b"host", b"testserver")]
        if form is not None:
            headers.append((
                b"content-type",
                b"application/x-www-form-urlencoded"
            ))
        if self.cookie:
            headers.append((
                b"cookie",
                f"{main.SESSION_COOKIE_NAME}={self.cookie}".encode("utf-8")
            ))

        messages = []
        request_sent = False

        async def receive():
            nonlocal request_sent
            if request_sent:
                return {"type": "http.disconnect"}
            request_sent = True
            return {
                "type": "http.request",
                "body": body,
                "more_body": False
            }

        async def send(message):
            messages.append(message)

        raw_path = path.encode("utf-8")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": raw_path,
            "query_string": b"",
            "headers": headers,
            "server": ("testserver", 80),
            "client": ("testclient", 50000),
            "root_path": "",
            "state": {}
        }
        asyncio.run(main.app(scope, receive, send))

        response_start = next(
            message
            for message in messages
            if message["type"] == "http.response.start"
        )
        response_body = b"".join(
            message.get("body", b"")
            for message in messages
            if message["type"] == "http.response.body"
        )
        response_headers = dict(response_start["headers"])

        set_cookie = response_headers.get(b"set-cookie")
        if set_cookie:
            parsed_cookie = SimpleCookie()
            parsed_cookie.load(set_cookie.decode("latin-1"))
            session = parsed_cookie.get(main.SESSION_COOKIE_NAME)
            if session:
                self.cookie = "" if session["max-age"] == "0" else session.value

        try:
            data = json.loads(response_body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            data = response_body

        return {
            "status": response_start["status"],
            "data": data,
            "headers": response_headers
        }


class StudentPortalFlowTest(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_database = database.DATABASE
        database.DATABASE = os.path.join(
            self.temp_dir.name,
            "attendance.db"
        )
        main.startup()
        self.admin = APIClient()

        conn = database.get_connection()
        conn.executemany(
            """
            INSERT INTO students (student_id, name, class_name, status)
            VALUES (?, ?, ?, 'active')
            """,
            [
                ("S-100", "Asha Student", "Class 10"),
                ("S-200", "Bikash Student", "Class 11")
            ]
        )
        conn.executemany(
            """
            INSERT INTO attendance
            (
                student_id, name, class_name,
                attendance_date, attendance_time, status
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "S-100", "Asha Student", "Class 10",
                    "2026-01-10", "09:00:00", "Present"
                ),
                (
                    "S-200", "Bikash Student", "Class 11",
                    "2026-01-10", "09:01:00", "Present"
                )
            ]
        )
        conn.commit()
        conn.close()

    def tearDown(self):
        database.DATABASE = self.previous_database
        self.temp_dir.cleanup()

    def login(self, client, username, password):
        return client.request(
            "POST",
            "/login",
            {"username": username, "password": password}
        )

    def test_admin_manages_student_login_and_private_attendance(self):
        self.assertEqual(
            self.admin.request("GET", "/admin/student-accounts")["status"],
            401
        )
        self.assertEqual(
            self.admin.request("GET", "/user/profile")["status"],
            401
        )

        admin_login = self.login(self.admin, "admin", "admin123")
        self.assertEqual(admin_login["status"], 200)
        self.assertEqual(
            self.admin.request("GET", "/admin/student-accounts")["status"],
            200
        )

        created = self.admin.request(
            "POST",
            "/admin/student-accounts/S-100",
            {"password": "student-password"}
        )
        self.assertEqual(created["status"], 200)
        created = self.admin.request(
            "POST",
            "/admin/student-accounts/S-200",
            {"password": "other-password"}
        )
        self.assertEqual(created["status"], 200)

        old_student = APIClient()
        old_login = self.login(old_student, "S-100", "student-password")
        self.assertEqual(old_login["status"], 200)
        self.assertEqual(
            old_student.request("GET", "/session")["data"]["role"],
            "user"
        )

        updated = self.admin.request(
            "PUT",
            "/admin/student-accounts/S-100",
            {"new_student_id": "S-101"}
        )
        self.assertEqual(updated["status"], 200)
        self.assertEqual(updated["data"]["student_id"], "S-101")
        self.assertEqual(old_student.request("GET", "/session")["status"], 401)

        conn = database.get_connection()
        attendance_ids = {
            row["student_id"]
            for row in conn.execute(
                "SELECT student_id FROM attendance"
            ).fetchall()
        }
        conn.close()
        self.assertEqual(attendance_ids, {"S-101", "S-200"})

        collision = self.admin.request(
            "PUT",
            "/admin/student-accounts/S-101",
            {"new_student_id": "S-200"}
        )
        self.assertEqual(collision["status"], 409)

        student = APIClient()
        self.assertEqual(
            self.login(student, "S-101", "student-password")["status"],
            200
        )
        profile = student.request("GET", "/user/profile")
        self.assertEqual(profile["data"]["student_id"], "S-101")
        self.assertEqual(profile["data"]["name"], "Asha Student")

        attendance = student.request("GET", "/user/attendance")
        self.assertEqual(attendance["status"], 200)
        self.assertEqual(len(attendance["data"]), 1)
        self.assertEqual(attendance["data"][0]["student_id"], "S-101")
        self.assertEqual(
            student.request("GET", "/admin/student-accounts")["status"],
            403
        )

        reset = self.admin.request(
            "PUT",
            "/admin/student-accounts/S-101/password",
            {"password": "new-student-password"}
        )
        self.assertEqual(reset["status"], 200)
        self.assertEqual(student.request("GET", "/session")["status"], 401)

        self.assertEqual(
            self.login(APIClient(), "S-101", "student-password")["status"],
            401
        )

        logged_in_student = APIClient()
        self.assertEqual(
            self.login(
                logged_in_student,
                "S-101",
                "new-student-password"
            )["status"],
            200
        )
        logout = logged_in_student.request("POST", "/logout")
        self.assertEqual(logout["status"], 200)
        self.assertEqual(
            logged_in_student.request("GET", "/session")["status"],
            401
        )

        self.assertEqual(
            self.login(APIClient(), "S-100", "student-password")["status"],
            401
        )

    def test_sqlite_student_api_uses_shared_database(self):
        conn = database.get_connection()
        try:
            result = student_api.register_student(
                student_id="API-300",
                name="API Student",
                class_name="Class 12",
                db=conn
            )
            self.assertEqual(result["student_id"], "API-300")

            students = student_api.get_students(db=conn)
            self.assertEqual(students[0]["name"], "API Student")
        finally:
            conn.close()

        self.assertEqual(
            models.Student(
                id=1,
                student_id="API-300",
                name="API Student",
                class_name="Class 12"
            ).status,
            "active"
        )

    def test_dashboard_stats_match_attendance_records(self):
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        conn = database.get_connection()
        conn.execute(
            """
            INSERT INTO attendance
            (
                student_id, name, class_name,
                attendance_date, attendance_time, status
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("S-100", "Asha Student", "Class 10", today, "09:00:00", "Present")
        )
        conn.commit()
        conn.close()

        self.login(self.admin, "admin", "admin123")
        response = self.admin.request("GET", "/admin/stats")
        self.assertEqual(response["status"], 200)
        self.assertEqual(response["data"]["total_students"], 2)
        self.assertEqual(response["data"]["present_count"], 1)
        self.assertEqual(response["data"]["absent_count"], 1)
        self.assertEqual(response["data"]["total_attendance"], 3)


if __name__ == "__main__":
    unittest.main()
