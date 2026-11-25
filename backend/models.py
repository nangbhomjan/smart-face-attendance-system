from dataclasses import dataclass
from typing import Optional


@dataclass
class Student:
    id: int
    student_id: str
    name: str
    class_name: str
    face_encoding: Optional[str] = None
    status: str = "active"


@dataclass
class User:
    id: int
    username: str
    password: str
    role: str = "user"
    status: str = "active"
    session_version: int = 0


@dataclass
class Attendance:
    id: int
    student_id: str
    name: str
    class_name: str
    attendance_date: str
    attendance_time: str
    status: str = "Present"
    created_at: Optional[str] = None