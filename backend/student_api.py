import sqlite3

from fastapi import APIRouter, Depends, HTTPException

from database import get_db

router = APIRouter(prefix="/students", tags=["Students"])


@router.post("/")
def register_student(
    student_id: str,
    name: str,
    class_name: str,
    db: sqlite3.Connection = Depends(get_db)
):
    student_id = student_id.strip()
    name = name.strip()
    class_name = class_name.strip()

    if not student_id or not name or not class_name:
        raise HTTPException(
            status_code=400,
            detail="Student ID, name, and class are required."
        )

    existing_student = (
        db.execute(
            "SELECT id FROM students WHERE student_id = ?",
            (student_id,)
        ).fetchone()
    )

    if existing_student:
        raise HTTPException(
            status_code=409,
            detail="This Student ID is already registered."
        )

    db.execute(
        """
        INSERT INTO students (student_id, name, class_name)
        VALUES (?, ?, ?)
        """,
        (student_id, name, class_name)
    )
    db.commit()

    return {
        "message": "Student registered successfully",
        "student_id": student_id,
        "name": name,
        "class_name": class_name
    }


@router.get("/")
def get_students(db: sqlite3.Connection = Depends(get_db)):
    rows = db.execute(
        """
        SELECT id, student_id, name, class_name, status
        FROM students
        ORDER BY id DESC
        """
    ).fetchall()
    return [dict(row) for row in rows]