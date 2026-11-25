import os
import io
import json
import datetime
import hashlib
import hmac
import secrets
import time

import cv2
import numpy as np
import face_recognition
import bcrypt

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    Form,
    HTTPException,
    Request,
    Response
)

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import (
    StreamingResponse,
    RedirectResponse,
    FileResponse
)

from fastapi.staticfiles import StaticFiles

from database import get_connection, create_tables


# =========================================================
# APPLICATION
# =========================================================

app = FastAPI(
    title="Smart Face Attendance System",
    description="Face Recognition Based Smart Attendance System",
    version="6.0"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

FRONTEND_PATH = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "frontend"
    )
)


# =========================================================
# FACE SETTINGS
# =========================================================

# 0.60 = balanced
# Lower = stricter
FACE_TOLERANCE = 0.60

# Face encoding always contains 128 values
FACE_ENCODING_SIZE = 128

SESSION_COOKIE_NAME = "attendance_session"
SESSION_MAX_AGE = 8 * 60 * 60
SESSION_SECRET = os.environ.get("SESSION_SECRET_KEY")

if not SESSION_SECRET:
    SESSION_SECRET = secrets.token_urlsafe(32)


# =========================================================
# STARTUP
# =========================================================

@app.on_event("startup")
def startup():

    print("=" * 70)
    print("SMART FACE ATTENDANCE SYSTEM")
    print("=" * 70)

    create_tables()

    create_default_admin()

    print("Database initialized.")
    print("Frontend:", FRONTEND_PATH)
    print("=" * 70)


# =========================================================
# DEFAULT ADMIN
# =========================================================

def create_default_admin():

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT id
            FROM users
            WHERE username = ?
            """,
            ("admin",)
        )

        existing = cursor.fetchone()

        if not existing:

            password = "admin123"

            hashed_password = bcrypt.hashpw(
                password.encode("utf-8"),
                bcrypt.gensalt()
            ).decode("utf-8")

            cursor.execute(
                """
                INSERT INTO users
                (
                    username,
                    password,
                    role
                )
                VALUES (?, ?, ?)
                """,
                (
                    "admin",
                    hashed_password,
                    "admin"
                )
            )

            conn.commit()

            print("Default admin created.")
            print("Username: admin")
            print("Password: admin123")

    finally:

        conn.close()


# =========================================================
# ROOT
# =========================================================

@app.get("/")
def root():

    return RedirectResponse(
        url="/login.html"
    )


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
def health():

    return {
        "success": True,
        "status": "running",
        "message": "Smart Face Attendance System API is running"
    }


# =========================================================
# FACE ATTENDANCE PAGE
# =========================================================

@app.get("/face-attendance")
def face_attendance_page():

    return RedirectResponse(
        url="/record-attendance.html"
    )


# =========================================================
# IMAGE READER
# =========================================================

async def read_image(file: UploadFile):

    contents = await file.read()

    if not contents:

        raise HTTPException(
            status_code=400,
            detail="Camera image is empty."
        )

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise HTTPException(
            status_code=400,
            detail="Could not read camera image."
        )

    print(
        f"Camera image received: "
        f"{image.shape[1]}x{image.shape[0]}"
    )

    return image


# =========================================================
# FACE ENCODING
# =========================================================

def get_face_encoding(image):

    if image is None:

        raise HTTPException(
            status_code=400,
            detail="Invalid camera image."
        )

    # -----------------------------------------------------
    # BGR -> RGB
    # -----------------------------------------------------

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # -----------------------------------------------------
    # FACE DETECTION
    # -----------------------------------------------------

    face_locations = face_recognition.face_locations(
        rgb_image,
        model="hog"
    )

    print(
        "FACE LOCATIONS:",
        face_locations
    )

    # -----------------------------------------------------
    # NO FACE
    # -----------------------------------------------------

    if len(face_locations) == 0:

        raise HTTPException(
            status_code=400,
            detail=(
                "No face detected. "
                "Please face the camera clearly "
                "and make sure there is enough light."
            )
        )

    # -----------------------------------------------------
    # MULTIPLE FACES
    # -----------------------------------------------------

    if len(face_locations) > 1:

        raise HTTPException(
            status_code=400,
            detail=(
                "Multiple faces detected. "
                "Please keep only one person "
                "in front of the camera."
            )
        )

    # -----------------------------------------------------
    # GENERATE ENCODING
    # -----------------------------------------------------

    encodings = face_recognition.face_encodings(
        rgb_image,
        face_locations,
        num_jitters=1
    )

    print(
        "NUMBER OF ENCODINGS:",
        len(encodings)
    )

    if len(encodings) == 0:

        raise HTTPException(
            status_code=400,
            detail=(
                "Face encoding failed. "
                "Please improve lighting and "
                "look directly at the camera."
            )
        )

    encoding = np.asarray(
        encodings[0],
        dtype=np.float64
    )

    # -----------------------------------------------------
    # VALIDATE ENCODING
    # -----------------------------------------------------

    if encoding.size != FACE_ENCODING_SIZE:

        raise HTTPException(
            status_code=400,
            detail="Invalid face encoding."
        )

    print(
        "LIVE ENCODING LENGTH:",
        encoding.size
    )

    return encoding


# =========================================================
# LOAD STORED FACE ENCODING
# =========================================================

def load_face_encoding(encoding_data):

    if encoding_data is None:

        return None

    try:

        # =================================================
        # CASE 1:
        # SQLite BLOB / bytes / memoryview
        # =================================================

        if isinstance(
            encoding_data,
            memoryview
        ):

            encoding_data = (
                encoding_data.tobytes()
            )

        if isinstance(
            encoding_data,
            bytes
        ):

            # ---------------------------------------------
            # First try binary float64
            # ---------------------------------------------

            try:

                encoding = np.frombuffer(
                    encoding_data,
                    dtype=np.float64
                )

                if encoding.size == FACE_ENCODING_SIZE:

                    return encoding.astype(
                        np.float64
                    )

            except Exception:

                pass

            # ---------------------------------------------
            # Try JSON stored as bytes
            # ---------------------------------------------

            try:

                text = encoding_data.decode(
                    "utf-8"
                )

                values = json.loads(text)

                encoding = np.asarray(
                    values,
                    dtype=np.float64
                )

                if encoding.size == FACE_ENCODING_SIZE:

                    return encoding

            except Exception:

                pass

            return None

        # =================================================
        # CASE 2:
        # String / JSON
        # =================================================

        if isinstance(
            encoding_data,
            str
        ):

            text = encoding_data.strip()

            if not text:

                return None

            try:

                values = json.loads(text)

                encoding = np.asarray(
                    values,
                    dtype=np.float64
                )

                if encoding.size == FACE_ENCODING_SIZE:

                    return encoding

            except Exception:

                pass

            # ---------------------------------------------
            # Try comma-separated numbers
            # ---------------------------------------------

            try:

                values = [
                    float(x.strip())
                    for x in text.split(",")
                ]

                encoding = np.asarray(
                    values,
                    dtype=np.float64
                )

                if encoding.size == FACE_ENCODING_SIZE:

                    return encoding

            except Exception:

                pass

            return None

        # =================================================
        # CASE 3:
        # List / tuple / NumPy array
        # =================================================

        if isinstance(
            encoding_data,
            (list, tuple, np.ndarray)
        ):

            encoding = np.asarray(
                encoding_data,
                dtype=np.float64
            )

            if encoding.size == FACE_ENCODING_SIZE:

                return encoding

            return None

    except Exception as e:

        print(
            "Encoding loading error:",
            e
        )

        return None

    return None


# =========================================================
# FACE DISTANCE
# =========================================================

def calculate_face_distance(
    known_encoding,
    unknown_encoding
):

    try:

        known_encoding = np.asarray(
            known_encoding,
            dtype=np.float64
        )

        unknown_encoding = np.asarray(
            unknown_encoding,
            dtype=np.float64
        )

        if (
            known_encoding.size
            != FACE_ENCODING_SIZE
        ):

            return 999.0

        if (
            unknown_encoding.size
            != FACE_ENCODING_SIZE
        ):

            return 999.0

        distance = face_recognition.face_distance(
            [known_encoding],
            unknown_encoding
        )[0]

        return float(distance)

    except Exception as e:

        print(
            "Face distance error:",
            e
        )

        return 999.0


# =========================================================
# FIND BEST STUDENT
# =========================================================

def find_best_student(
    cursor,
    unknown_encoding
):

    cursor.execute(
        """
        SELECT
            id,
            student_id,
            name,
            class_name,
            face_encoding,
            status
        FROM students
        WHERE status = 'active'
        ORDER BY id ASC
        """
    )

    students = cursor.fetchall()

    print()
    print("=" * 70)
    print("FACE MATCHING")
    print("=" * 70)

    if not students:

        print("NO ACTIVE STUDENTS FOUND")
        print("=" * 70)

        return None, 999.0

    best_student = None
    best_distance = 999.0

    for student in students:

        student_id = student["student_id"]
        student_name = student["name"]

        known_encoding = load_face_encoding(
            student["face_encoding"]
        )

        # -------------------------------------------------
        # INVALID STORED ENCODING
        # -------------------------------------------------

        if known_encoding is None:

            print(
                f"{student_id} "
                f"{student_name} "
                "-> INVALID ENCODING"
            )

            continue

        # -------------------------------------------------
        # DISTANCE
        # -------------------------------------------------

        distance = calculate_face_distance(
            known_encoding,
            unknown_encoding
        )

        print(
            f"{student_id} "
            f"{student_name} "
            f"-> Distance: {distance:.4f}"
        )

        # -------------------------------------------------
        # BEST MATCH
        # -------------------------------------------------

        if distance < best_distance:

            best_distance = distance

            best_student = student

    print("-" * 70)

    if best_student:

        print(
            "BEST MATCH:",
            best_student["student_id"],
            best_student["name"]
        )

        print(
            "BEST DISTANCE:",
            f"{best_distance:.4f}"
        )

    else:

        print(
            "BEST MATCH: NONE"
        )

        print(
            "BEST DISTANCE: 999.0000"
        )

    print("=" * 70)

    return best_student, best_distance


# =========================================================
# REGISTER STUDENT
# =========================================================

@app.post("/register-student")
async def register_student(
    student_id: str = Form(...),
    name: str = Form(...),
    class_name: str = Form(...),
    file: UploadFile = File(...)
):

    student_id = student_id.strip()
    name = name.strip()
    class_name = class_name.strip()

    if not student_id:

        raise HTTPException(
            status_code=400,
            detail="Student ID is required."
        )

    if not name:

        raise HTTPException(
            status_code=400,
            detail="Student name is required."
        )

    if not class_name:

        raise HTTPException(
            status_code=400,
            detail="Class is required."
        )

    conn = get_connection()
    cursor = conn.cursor()

    try:

        # =================================================
        # CHECK STUDENT ID
        # =================================================

        cursor.execute(
            """
            SELECT id
            FROM students
            WHERE student_id = ?
            """,
            (student_id,)
        )

        existing = cursor.fetchone()

        if existing:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Student ID already exists. "
                    "Use another ID."
                )
            )

        # =================================================
        # READ IMAGE
        # =================================================

        image = await read_image(file)

        # =================================================
        # FACE ENCODING
        # =================================================

        encoding = get_face_encoding(
            image
        )

        # =================================================
        # CHECK DUPLICATE FACE
        # =================================================

        cursor.execute(
            """
            SELECT
                id,
                student_id,
                name,
                face_encoding
            FROM students
            WHERE status = 'active'
            """
        )

        students = cursor.fetchall()

        for student in students:

            known_encoding = load_face_encoding(
                student["face_encoding"]
            )

            if known_encoding is None:

                continue

            distance = calculate_face_distance(
                known_encoding,
                encoding
            )

            print(
                "Registration comparison:",
                student["student_id"],
                "distance=",
                round(distance, 4)
            )

            if distance <= FACE_TOLERANCE:

                raise HTTPException(
                    status_code=400,
                    detail=(
                        "This face is already registered "
                        f"with student ID "
                        f"{student['student_id']}."
                    )
                )

        # =================================================
        # SAVE AS BINARY FLOAT64
        # =================================================

        encoding_bytes = np.asarray(
            encoding,
            dtype=np.float64
        ).tobytes()

        cursor.execute(
            """
            INSERT INTO students
            (
                student_id,
                name,
                class_name,
                face_encoding,
                status
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                student_id,
                name,
                class_name,
                encoding_bytes,
                "active"
            )
        )

        conn.commit()

        print()
        print("=" * 60)
        print("STUDENT REGISTERED")
        print(
            student_id,
            name,
            class_name
        )
        print("=" * 60)

        return {
            "success": True,
            "message": "Student registered successfully.",
            "student": {
                "student_id": student_id,
                "name": name,
                "class_name": class_name
            }
        }

    finally:

        conn.close()


# =========================================================
# MARK ATTENDANCE
# =========================================================

@app.post("/mark-attendance")
async def mark_attendance(
    file: UploadFile = File(...)
):

    conn = get_connection()
    cursor = conn.cursor()

    try:

        # =================================================
        # READ LIVE CAMERA IMAGE
        # =================================================

        image = await read_image(
            file
        )

        # =================================================
        # GENERATE LIVE FACE ENCODING
        # =================================================

        unknown_encoding = get_face_encoding(
            image
        )

        print()
        print("=" * 70)
        print("LIVE FACE DETECTED")
        print(
            "Encoding length:",
            len(unknown_encoding)
        )
        print("=" * 70)

        # =================================================
        # FIND BEST STUDENT
        # =================================================

        matched_student, best_distance = find_best_student(
            cursor,
            unknown_encoding
        )

        # =================================================
        # NO REGISTERED STUDENT
        # =================================================

        if matched_student is None:

            raise HTTPException(
                status_code=404,
                detail=(
                    "No valid registered face found. "
                    "Please register the student again."
                )
            )

        # =================================================
        # FACE NOT MATCHED
        # =================================================

        if best_distance > FACE_TOLERANCE:

            raise HTTPException(
                status_code=404,
                detail=(
                    "Face not recognized. "
                    f"Best distance: "
                    f"{best_distance:.3f}. "
                    "Please look directly at the camera."
                )
            )

        # =================================================
        # CURRENT DATE AND TIME
        # =================================================

        now = datetime.datetime.now()

        attendance_date = now.strftime(
            "%Y-%m-%d"
        )

        attendance_time = now.strftime(
            "%H:%M:%S"
        )

        # =================================================
        # CHECK DUPLICATE ATTENDANCE
        # =================================================

        cursor.execute(
            """
            SELECT
                id,
                attendance_date,
                attendance_time,
                status
            FROM attendance
            WHERE student_id = ?
            AND class_name = ?
            AND attendance_date = ?
            """,
            (
                matched_student["student_id"],
                matched_student["class_name"],
                attendance_date
            )
        )

        already_marked = cursor.fetchone()

        # =================================================
        # ALREADY MARKED
        # =================================================

        if already_marked:

            print(
                "Attendance already marked today."
            )

            return {
                "success": False,
                "already_marked": True,
                "message": (
                    "Attendance already marked today."
                ),

                "student": {
                    "student_id":
                        matched_student["student_id"],

                    "name":
                        matched_student["name"],

                    "class_name":
                        matched_student["class_name"]
                },

                "attendance": {
                    "date":
                        attendance_date,

                    "time":
                        already_marked["attendance_time"],

                    "status":
                        already_marked["status"]
                        or "Present"
                },

                "face_distance":
                    round(
                        best_distance,
                        4
                    )
            }

        # =================================================
        # INSERT ATTENDANCE
        # =================================================

        cursor.execute(
            """
            INSERT INTO attendance
            (
                student_id,
                name,
                class_name,
                attendance_date,
                attendance_time,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                matched_student["student_id"],
                matched_student["name"],
                matched_student["class_name"],
                attendance_date,
                attendance_time,
                "Present"
            )
        )

        conn.commit()

        # =================================================
        # SUCCESS MESSAGE
        # =================================================

        print()
        print("=" * 70)
        print("ATTENDANCE MARKED SUCCESSFULLY")
        print(
            "Student ID:",
            matched_student["student_id"]
        )
        print(
            "Name:",
            matched_student["name"]
        )
        print(
            "Class:",
            matched_student["class_name"]
        )
        print(
            "Date:",
            attendance_date
        )
        print(
            "Time:",
            attendance_time
        )
        print(
            "Face Distance:",
            round(best_distance, 4)
        )
        print("=" * 70)

        return {
            "success": True,
            "already_marked": False,
            "message": (
                "Attendance marked successfully."
            ),

            "student": {
                "student_id":
                    matched_student["student_id"],

                "name":
                    matched_student["name"],

                "class_name":
                    matched_student["class_name"]
            },

            "attendance": {
                "date":
                    attendance_date,

                "time":
                    attendance_time,

                "status":
                    "Present"
            },

            "face_distance":
                round(
                    best_distance,
                    4
                )
        }

    finally:

        conn.close()


# =========================================================
# LOGIN
# =========================================================

@app.post("/login")
def login(
    response: Response,
    username: str = Form(...),
    password: str = Form(...)
):

    username = username.strip()

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT
                id,
                username,
                password,
                role,
                status,
                session_version
            FROM users
            WHERE username = ?
            """,
            (username,)
        )

        user = cursor.fetchone()

        if not user:

            raise HTTPException(
                status_code=401,
                detail="Invalid username or password."
            )

        if user["status"] != "active":

            raise HTTPException(
                status_code=403,
                detail="This account is inactive. Contact an administrator."
            )

        stored_password = user["password"]

        try:

            password_match = bcrypt.checkpw(
                password.encode("utf-8"),
                stored_password.encode("utf-8")
            )

        except (TypeError, ValueError):

            password_match = False

        if not password_match:

            raise HTTPException(
                status_code=401,
                detail="Invalid username or password."
            )

        if user["role"] not in ("admin", "user"):
            raise HTTPException(
                status_code=403,
                detail="This account type cannot sign in."
            )

        if user["role"] == "user":
            student = cursor.execute(
                """
                SELECT id
                FROM students
                WHERE student_id = ?
                AND status = 'active'
                """,
                (user["username"],)
            ).fetchone()
            if not student:
                raise HTTPException(
                    status_code=403,
                    detail="This account is not linked to an active student."
                )

        expires_at = int(time.time()) + SESSION_MAX_AGE
        session_payload = (
            f"{user['id']}.{expires_at}.{user['session_version']}"
        )
        cookie_payload = f"{user['id']}.{expires_at}"
        signature = hmac.new(
            SESSION_SECRET.encode("utf-8"),
            session_payload.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()

        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=f"{cookie_payload}.{signature}",
            max_age=SESSION_MAX_AGE,
            httponly=True,
            secure=os.environ.get("COOKIE_SECURE", "").lower() == "true",
            samesite="lax",
            path="/"
        )

        return {
            "success": True,
            "message": "Login successful.",
            "id": user["id"],
            "username": user["username"],
            "role": user["role"]
        }

    finally:

        conn.close()


@app.post("/logout")
def logout(request: Request, response: Response):

    try:
        user = get_session_user(request)
    except HTTPException:
        user = None

    if user:
        conn = get_connection()
        try:
            conn.execute(
                """
                UPDATE users
                SET session_version = session_version + 1
                WHERE id = ?
                """,
                (user["id"],)
            )
            conn.commit()
        finally:
            conn.close()

    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=os.environ.get("COOKIE_SECURE", "").lower() == "true",
        samesite="lax"
    )

    return {
        "success": True,
        "message": "Logged out successfully."
    }


def get_session_user(request: Request):

    session_cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
    try:
        user_id_text, expires_at_text, provided_signature = (
            session_cookie.split(".", 2)
        )
        user_id = int(user_id_text)
        expires_at = int(expires_at_text)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=401,
            detail="Please sign in to continue."
        )

    if expires_at < int(time.time()):
        raise HTTPException(
            status_code=401,
            detail="Your session has expired. Please sign in again."
        )

    conn = get_connection()
    try:
        user = conn.execute(
            """
            SELECT id, username, role, status, session_version
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()
    finally:
        conn.close()

    if not user or user["status"] != "active":
        raise HTTPException(
            status_code=401,
            detail="Your account is not active. Please sign in again."
        )

    session_payload = (
        f"{user_id}.{expires_at}.{user['session_version']}"
    )
    expected_signature = hmac.new(
        SESSION_SECRET.encode("utf-8"),
        session_payload.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(provided_signature, expected_signature):
        raise HTTPException(
            status_code=401,
            detail="Your session is no longer valid. Please sign in again."
        )

    return user


def require_admin(request: Request):

    user = get_session_user(request)
    if user["role"] != "admin":
        raise HTTPException(
            status_code=403,
            detail="Administrator access is required."
        )

    return user


def require_student(request: Request):

    user = get_session_user(request)
    if user["role"] != "user":
        raise HTTPException(
            status_code=403,
            detail="Student access is required."
        )

    return user


@app.get("/session")
def get_current_session(request: Request):

    user = get_session_user(request)
    return {
        "id": user["id"],
        "username": user["username"],
        "role": user["role"]
    }


# =========================================================
# ADMIN STATS
# =========================================================

@app.get("/admin/stats")
def admin_stats(request: Request):

    require_admin(request)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM students
            WHERE status = 'active'
            """
        )

        total_students = cursor.fetchone()[0]

        today = datetime.datetime.now().strftime(
            "%Y-%m-%d"
        )

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE attendance_date = ?
            """,
            (today,)
        )

        today_attendance = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT COUNT(DISTINCT a.student_id)
            FROM attendance a
            JOIN students s
                ON s.student_id = a.student_id
            WHERE a.attendance_date = ?
            AND s.status = 'active'
            AND LOWER(TRIM(COALESCE(a.status, ''))) = 'present'
            """,
            (today,)
        )
        present_count = cursor.fetchone()[0]
        absent_count = max(total_students - present_count, 0)

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            """
        )
        total_attendance = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM users
            """
        )

        total_users = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT COUNT(DISTINCT class_name)
            FROM students
            WHERE status = 'active'
            """
        )

        total_classes = cursor.fetchone()[0]

        return {
            "success": True,
            "total_students": total_students,
            "today_attendance": today_attendance,
            "present_count": present_count,
            "absent_count": absent_count,
            "total_attendance": total_attendance,
            "total_users": total_users,
            "total_classes": total_classes
        }

    finally:

        conn.close()


# =========================================================
# STUDENT ATTENDANCE SUMMARY
# =========================================================

@app.get("/admin/student-attendance-summary")
def student_attendance_summary(request: Request):

    require_admin(request)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT
                s.student_id,
                s.name,
                s.class_name,
                COUNT(a.id) AS attendance_count
            FROM students s
            LEFT JOIN attendance a
                ON s.student_id = a.student_id
            WHERE s.status = 'active'
            GROUP BY
                s.student_id,
                s.name,
                s.class_name
            ORDER BY s.student_id
            """
        )

        rows = cursor.fetchall()

        result = []

        for row in rows:

            result.append({
                "student_id":
                    row["student_id"],

                "name":
                    row["name"],

                "class_name":
                    row["class_name"],

                "attendance_count":
                    row["attendance_count"]
            })

        return result

    finally:

        conn.close()


# =========================================================
# GET USERS
# =========================================================

@app.get("/admin/student-accounts")
def get_student_accounts(request: Request):

    require_admin(request)

    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT
                s.student_id,
                s.name,
                s.class_name,
                s.status AS student_status,
                u.id AS user_id,
                u.role AS account_role,
                u.status AS account_status
            FROM students s
            LEFT JOIN users u
                ON u.username = s.student_id
            ORDER BY s.student_id
            """
        ).fetchall()

        return [
            {
                "student_id": row["student_id"],
                "name": row["name"],
                "class_name": row["class_name"],
                "student_status": row["student_status"],
                "account_id": (
                    row["user_id"]
                    if row["account_role"] == "user"
                    else None
                ),
                "account_exists": row["account_role"] == "user",
                "account_status": (
                    row["account_status"]
                    if row["account_role"] == "user"
                    else None
                ),
                "username_conflict": (
                    row["user_id"] is not None
                    and row["account_role"] != "user"
                )
            }
            for row in rows
        ]
    finally:
        conn.close()


@app.post("/admin/student-accounts/{student_id}")
def create_student_account(
    student_id: str,
    request: Request,
    password: str = Form(...)
):

    require_admin(request)
    student_id = student_id.strip()
    validate_student_password(password)

    conn = get_connection()
    try:
        student = conn.execute(
            """
            SELECT student_id, status
            FROM students
            WHERE student_id = ?
            """,
            (student_id,)
        ).fetchone()

        if not student:
            raise HTTPException(
                status_code=404,
                detail="Student not found."
            )

        if student["status"] != "active":
            raise HTTPException(
                status_code=400,
                detail="Login accounts can only be created for active students."
            )

        existing = conn.execute(
            """
            SELECT id
            FROM users
            WHERE username = ?
            """,
            (student_id,)
        ).fetchone()

        if existing:
            raise HTTPException(
                status_code=409,
                detail="An account already uses this student ID."
            )

        hashed_password = bcrypt.hashpw(
            password.encode("utf-8"),
            bcrypt.gensalt()
        ).decode("utf-8")

        conn.execute(
            """
            INSERT INTO users (username, password, role, status)
            VALUES (?, ?, 'user', 'active')
            """,
            (student_id, hashed_password)
        )
        conn.commit()

        return {
            "success": True,
            "message": "Student login account created."
        }
    finally:
        conn.close()


@app.put("/admin/student-accounts/{student_id}")
def update_student_account_id(
    student_id: str,
    request: Request,
    new_student_id: str = Form(...)
):

    require_admin(request)
    student_id = student_id.strip()
    new_student_id = new_student_id.strip()

    if not new_student_id:
        raise HTTPException(
            status_code=400,
            detail="New Student ID is required."
        )

    conn = get_connection()
    try:
        student = conn.execute(
            """
            SELECT student_id
            FROM students
            WHERE student_id = ?
            """,
            (student_id,)
        ).fetchone()
        if not student:
            raise HTTPException(
                status_code=404,
                detail="Student not found."
            )

        if new_student_id != student_id:
            existing_student = conn.execute(
                """
                SELECT id
                FROM students
                WHERE student_id = ?
                """,
                (new_student_id,)
            ).fetchone()
            existing_user = conn.execute(
                """
                SELECT id
                FROM users
                WHERE username = ?
                """,
                (new_student_id,)
            ).fetchone()
            if existing_student or existing_user:
                raise HTTPException(
                    status_code=409,
                    detail="That Student ID is already in use."
                )

            conn.execute(
                "UPDATE students SET student_id = ? WHERE student_id = ?",
                (new_student_id, student_id)
            )
            conn.execute(
                """
                UPDATE attendance
                SET student_id = ?
                WHERE student_id = ?
                """,
                (new_student_id, student_id)
            )
            conn.execute(
                """
                UPDATE users
                SET username = ?, session_version = session_version + 1
                WHERE username = ? AND role = 'user'
                """,
                (new_student_id, student_id)
            )
            conn.commit()

        return {
            "success": True,
            "message": "Student ID updated successfully.",
            "student_id": new_student_id
        }
    finally:
        conn.close()


@app.put("/admin/student-accounts/{student_id}/password")
def reset_student_account_password(
    student_id: str,
    request: Request,
    password: str = Form(...)
):

    require_admin(request)
    student_id = student_id.strip()
    validate_student_password(password)

    hashed_password = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")

    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            UPDATE users
            SET password = ?, session_version = session_version + 1
            WHERE username = ?
            AND role = 'user'
            """,
            (hashed_password, student_id)
        )

        if cursor.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Student login account not found."
            )

        conn.commit()

        return {
            "success": True,
            "message": "Student password reset successfully."
        }
    finally:
        conn.close()


def validate_student_password(password: str):

    if not password or len(password) < 8:
        raise HTTPException(
            status_code=400,
            detail="Password must be at least 8 characters."
        )

    if len(password.encode("utf-8")) > 72:
        raise HTTPException(
            status_code=400,
            detail="Password must not exceed 72 UTF-8 bytes."
        )


@app.get("/admin/users")
def get_users(request: Request):

    require_admin(request)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT
                id,
                username,
                role
            FROM users
            ORDER BY id DESC
            """
        )

        rows = cursor.fetchall()

        result = []

        for row in rows:

            result.append({
                "id":
                    row["id"],

                "username":
                    row["username"],

                "role":
                    row["role"]
            })

        return result

    finally:

        conn.close()


# =========================================================
# CREATE USER
# =========================================================

@app.post("/admin/users")
def create_user(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    role: str = Form("user")
):

    require_admin(request)
    username = username.strip()
    role = role.strip()

    if not username:

        raise HTTPException(
            status_code=400,
            detail="Username is required."
        )

    if not password:

        raise HTTPException(
            status_code=400,
            detail="Password is required."
        )

    if role not in ["admin", "user"]:

        raise HTTPException(
            status_code=400,
            detail="Invalid role."
        )

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT id
            FROM users
            WHERE username = ?
            """,
            (username,)
        )

        existing = cursor.fetchone()

        if existing:

            raise HTTPException(
                status_code=400,
                detail="Username already exists."
            )

        hashed_password = bcrypt.hashpw(
            password.encode("utf-8"),
            bcrypt.gensalt()
        ).decode("utf-8")

        cursor.execute(
            """
            INSERT INTO users
            (
                username,
                password,
                role
            )
            VALUES (?, ?, ?)
            """,
            (
                username,
                hashed_password,
                role
            )
        )

        conn.commit()

        return {
            "success": True,
            "message": "User created successfully."
        }

    finally:

        conn.close()


# =========================================================
# DELETE USER
# =========================================================

@app.delete("/admin/users/{user_id}")
def delete_user(
    request: Request,
    user_id: int
):

    require_admin(request)
    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT username
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        )

        user = cursor.fetchone()

        if not user:

            raise HTTPException(
                status_code=404,
                detail="User not found."
            )

        if user["username"] == "admin":

            raise HTTPException(
                status_code=400,
                detail="Default admin cannot be deleted."
            )

        cursor.execute(
            """
            DELETE FROM users
            WHERE id = ?
            """,
            (user_id,)
        )

        conn.commit()

        return {
            "success": True,
            "message": "User deleted successfully."
        }

    finally:

        conn.close()


# =========================================================
# RESET USER PASSWORD
# =========================================================

@app.put(
    "/admin/users/{user_id}/reset-password"
)
def reset_password(
    request: Request,
    user_id: int,
    password: str = Form(...)
):

    require_admin(request)
    if not password:

        raise HTTPException(
            status_code=400,
            detail="Password is required."
        )

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT id
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        )

        user = cursor.fetchone()

        if not user:

            raise HTTPException(
                status_code=404,
                detail="User not found."
            )

        hashed_password = bcrypt.hashpw(
            password.encode("utf-8"),
            bcrypt.gensalt()
        ).decode("utf-8")

        cursor.execute(
            """
            UPDATE users
            SET password = ?, session_version = session_version + 1
            WHERE id = ?
            """,
            (
                hashed_password,
                user_id
            )
        )

        conn.commit()

        return {
            "success": True,
            "message": "Password reset successfully."
        }

    finally:

        conn.close()


# =========================================================
# GET STUDENTS
# =========================================================

@app.get("/admin/students")
def get_students(request: Request):

    require_admin(request)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT
                id,
                student_id,
                name,
                class_name,
                status
            FROM students
            ORDER BY id DESC
            """
        )

        rows = cursor.fetchall()

        result = []

        for row in rows:

            result.append({
                "id":
                    row["id"],

                "student_id":
                    row["student_id"],

                "name":
                    row["name"],

                "class_name":
                    row["class_name"],

                "status":
                    row["status"]
            })

        return result

    finally:

        conn.close()


# =========================================================
# DELETE STUDENT
# =========================================================

@app.delete(
    "/admin/students/{student_id}"
)
def delete_student(
    request: Request,
    student_id: int
):

    require_admin(request)
    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT id
            FROM students
            WHERE id = ?
            """,
            (student_id,)
        )

        student = cursor.fetchone()

        if not student:

            raise HTTPException(
                status_code=404,
                detail="Student not found."
            )

        cursor.execute(
            """
            DELETE FROM students
            WHERE id = ?
            """,
            (student_id,)
        )

        conn.commit()

        return {
            "success": True,
            "message": "Student deleted successfully."
        }

    finally:

        conn.close()


# =========================================================
# GET ATTENDANCE
# =========================================================

@app.get("/admin/attendance")
def get_attendance(request: Request):

    require_admin(request)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT
                id,
                student_id,
                name,
                class_name,
                attendance_date,
                attendance_time,
                status
            FROM attendance
            ORDER BY
                attendance_date DESC,
                attendance_time DESC,
                id DESC
            """
        )

        rows = cursor.fetchall()

        result = []

        for row in rows:

            result.append({
                "id":
                    row["id"],

                "student_id":
                    row["student_id"],

                "name":
                    row["name"],

                "class_name":
                    row["class_name"],

                "date":
                    row["attendance_date"],

                "time":
                    row["attendance_time"],

                "status":
                    row["status"]
            })

        return result

    finally:

        conn.close()


# =========================================================
# DELETE ATTENDANCE
# =========================================================

@app.delete(
    "/admin/attendance/{attendance_id}"
)
def delete_attendance(
    request: Request,
    attendance_id: int
):

    require_admin(request)
    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT id
            FROM attendance
            WHERE id = ?
            """,
            (attendance_id,)
        )

        attendance = cursor.fetchone()

        if not attendance:

            raise HTTPException(
                status_code=404,
                detail="Attendance record not found."
            )

        cursor.execute(
            """
            DELETE FROM attendance
            WHERE id = ?
            """,
            (attendance_id,)
        )

        conn.commit()

        return {
            "success": True,
            "message": "Attendance deleted successfully."
        }

    finally:

        conn.close()


# =========================================================
# USER ATTENDANCE
# =========================================================

@app.get("/user/attendance")
def user_attendance(request: Request):

    user = require_student(request)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        student_id = user["username"].strip()
        cursor.execute(
            """
            SELECT student_id, name, class_name, status
            FROM students
            WHERE student_id = ?
            """,
            (student_id,)
        )
        student = cursor.fetchone()
        if not student or student["status"] != "active":
            raise HTTPException(
                status_code=403,
                detail="This account is not linked to an active student."
            )

        cursor.execute(
            """
            SELECT
                id,
                student_id,
                name,
                class_name,
                attendance_date,
                attendance_time,
                status
            FROM attendance
            WHERE student_id = ?
            ORDER BY
                attendance_date DESC,
                attendance_time DESC,
                id DESC
            """,
            (student_id.strip(),)
        )

        rows = cursor.fetchall()

        result = []

        for row in rows:

            result.append({
                "id":
                    row["id"],

                "student_id":
                    row["student_id"],

                "name":
                    row["name"],

                "class_name":
                    row["class_name"],

                "date":
                    row["attendance_date"],

                "time":
                    row["attendance_time"],

                "status":
                    row["status"]
            })

        return result

    finally:

        conn.close()


# =========================================================
# USER PROFILE
# =========================================================

@app.get("/user/profile")
def user_profile(request: Request):

    user = require_student(request)
    conn = get_connection()
    try:
        student = conn.execute(
            """
            SELECT student_id, name, class_name
            FROM students
            WHERE student_id = ?
            AND status = 'active'
            """,
            (user["username"],)
        ).fetchone()
    finally:
        conn.close()

    if not student:
        raise HTTPException(
            status_code=403,
            detail="This account is not linked to an active student."
        )

    return {
        "success": True,
        "student_id": student["student_id"],
        "name": student["name"],
        "class_name": student["class_name"]
    }


# =========================================================
# EXPORT EXCEL
# =========================================================

@app.get(
    "/admin/attendance/export/excel"
)
def export_excel(request: Request):

    require_admin(request)

    try:

        from openpyxl import Workbook

    except ImportError:

        raise HTTPException(
            status_code=500,
            detail="openpyxl is not installed."
        )

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT
                student_id,
                name,
                class_name,
                attendance_date,
                attendance_time,
                status
            FROM attendance
            ORDER BY
                attendance_date DESC,
                attendance_time DESC
            """
        )

        rows = cursor.fetchall()

        workbook = Workbook()

        sheet = workbook.active

        sheet.title = "Attendance"

        headers = [
            "Student ID",
            "Name",
            "Class",
            "Date",
            "Time",
            "Status"
        ]

        sheet.append(headers)

        for row in rows:

            sheet.append([
                row["student_id"],
                row["name"],
                row["class_name"],
                row["attendance_date"],
                row["attendance_time"],
                row["status"]
            ])

        for column in sheet.columns:

            max_length = 0

            column_letter = (
                column[0].column_letter
            )

            for cell in column:

                try:

                    length = len(
                        str(cell.value)
                    )

                    if length > max_length:

                        max_length = length

                except Exception:

                    pass

            sheet.column_dimensions[
                column_letter
            ].width = min(
                max_length + 2,
                40
            )

        output = io.BytesIO()

        workbook.save(output)

        output.seek(0)

        return StreamingResponse(
            output,
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            headers={
                "Content-Disposition":
                    "attachment; filename=attendance.xlsx"
            }
        )

    finally:

        conn.close()


# =========================================================
# EXPORT PDF
# =========================================================

@app.get(
    "/admin/attendance/export/pdf"
)
def export_pdf(request: Request):

    require_admin(request)

    try:

        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import (
            SimpleDocTemplate,
            Table,
            TableStyle
        )

    except ImportError:

        raise HTTPException(
            status_code=500,
            detail="reportlab is not installed."
        )

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT
                student_id,
                name,
                class_name,
                attendance_date,
                attendance_time,
                status
            FROM attendance
            ORDER BY
                attendance_date DESC,
                attendance_time DESC
            """
        )

        rows = cursor.fetchall()

        output = io.BytesIO()

        document = SimpleDocTemplate(
            output,
            pagesize=A4
        )

        data = [
            [
                "Student ID",
                "Name",
                "Class",
                "Date",
                "Time",
                "Status"
            ]
        ]

        for row in rows:

            data.append([
                row["student_id"],
                row["name"],
                row["class_name"],
                row["attendance_date"],
                row["attendance_time"],
                row["status"]
            ])

        table = Table(
            data,
            repeatRows=1
        )

        table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.grey
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.black
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    8
                ),
                (
                    "ALIGN",
                    (0, 0),
                    (-1, -1),
                    "CENTER"
                )
            ])
        )

        document.build([
            table
        ])

        output.seek(0)

        return StreamingResponse(
            output,
            media_type="application/pdf",
            headers={
                "Content-Disposition":
                    "attachment; filename=attendance.pdf"
            }
        )

    finally:

        conn.close()


# =========================================================
# FRONTEND PAGE ROUTES
# =========================================================

@app.get("/login.html")
def login_page():

    return FileResponse(
        os.path.join(
            FRONTEND_PATH,
            "login.html"
        )
    )


@app.get("/admin.html")
def admin_page():

    return FileResponse(
        os.path.join(
            FRONTEND_PATH,
            "admin.html"
        )
    )


@app.get("/student.html")
def student_page():

    return FileResponse(
        os.path.join(
            FRONTEND_PATH,
            "student.html"
        )
    )


@app.get("/registration.html")
def registration_page():

    return FileResponse(
        os.path.join(
            FRONTEND_PATH,
            "registration.html"
        )
    )


@app.get("/record-attendance.html")
def record_attendance_page():

    return FileResponse(
        os.path.join(
            FRONTEND_PATH,
            "record-attendance.html"
        )
    )


@app.get("/reports.html")
def reports_page():

    return FileResponse(
        os.path.join(
            FRONTEND_PATH,
            "reports.html"
        )
    )


@app.get("/users.html")
def users_page():

    return FileResponse(
        os.path.join(
            FRONTEND_PATH,
            "users.html"
        )
    )


# =========================================================
# STATIC FRONTEND
# =========================================================

if os.path.exists(FRONTEND_PATH):

    app.mount(
        "/",
        StaticFiles(
            directory=FRONTEND_PATH,
            html=True
        ),
        name="frontend"
    )


# =========================================================
# SERVER ENTRY
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )