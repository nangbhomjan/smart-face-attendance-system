import os
import sqlite3
from typing import Iterator


DATABASE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "attendance.db"
)


def get_connection() -> sqlite3.Connection:

    conn = sqlite3.connect(DATABASE, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def get_db() -> Iterator[sqlite3.Connection]:

    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def create_tables() -> None:

    conn = get_connection()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                status TEXT DEFAULT 'active',
                session_version INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        user_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(users)")
        }
        if "status" not in user_columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN status TEXT DEFAULT 'active'"
            )
        if "session_version" not in user_columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN "
                "session_version INTEGER NOT NULL DEFAULT 0"
            )

        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                face_encoding TEXT,
                status TEXT DEFAULT 'active',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        student_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(students)")
        }
        if "status" not in student_columns:
            conn.execute(
                "ALTER TABLE students ADD COLUMN status TEXT DEFAULT 'active'"
            )

        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                status TEXT DEFAULT 'Present',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(student_id, class_name, attendance_date)
            )
        """)

        conn.commit()
    finally:
        conn.close()
