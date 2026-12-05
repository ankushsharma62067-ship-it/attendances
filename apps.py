
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import cv2
import numpy as np
import pandas as pd
import sqlite3
import os
import threading
import av
from datetime import datetime, date

# ==========================================
# SMART AI ATTENDANCE SYSTEM
# COMPLETE SINGLE FILE PROJECT
# ==========================================

st.set_page_config(
    page_title="Smart AI Attendance",
    page_icon="🎓",
    layout="wide"
)

DB = "attendance.db"
PHOTO_DIR = "students"
MODEL = "trainer.yml"

ADMIN_USER = "admin"
ADMIN_PASSWORD = "admin123"

os.makedirs(PHOTO_DIR, exist_ok=True)

# ==========================================
# DATABASE
# ==========================================

def connect_db():
    return sqlite3.connect(DB, timeout=15)

def create_database():

    con = connect_db()
    cur = con.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS students(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            roll TEXT UNIQUE NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            attendance_date TEXT,
            attendance_time TEXT,
            UNIQUE(student_id, attendance_date)
        )
    """)

    con.commit()
    con.close()

create_database()

# ==========================================
# FACE DETECTION
# ==========================================

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

def detect_faces(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    return gray, faces

# ==========================================
# STUDENT REGISTRATION
# ==========================================

def register_student(name, roll, photos):

    con = connect_db()
    cur = con.cursor()

    try:

        cur.execute(
            "INSERT INTO students(name, roll) VALUES (?, ?)",
            (name, roll)
        )

        student_id = cur.lastrowid
        con.commit()

    except sqlite3.IntegrityError:

        con.close()
        return False, "Roll number already exists."

    con.close()

    folder = os.path.join(
        PHOTO_DIR, str(student_id)
    )

    os.makedirs(folder, exist_ok=True)

    saved = 0

    for index, photo in enumerate(photos):

        data = np.frombuffer(
            photo.getvalue(), np.uint8
        )

        image = cv2.imdecode(
            data, cv2.IMREAD_COLOR
        )

        if image is None:
            continue

        gray, faces = detect_faces(image)

        if len(faces) == 0:
            continue

        cv2.imwrite(
            os.path.join(folder, f"{index}.jpg"),
            image
        )

        saved += 1

    if saved == 0:

        con = connect_db()

        con.execute(
            "DELETE FROM students WHERE id = ?",
            (student_id,)
        )

        con.commit()
        con.close()

        os.rmdir(folder)

        return False, "No face found in uploaded photos."

    return True, f"Student registered with {saved} face photos."

# ==========================================
# TRAIN MODEL
# ==========================================

def train_model():

    con = connect_db()

    students = pd.read_sql_query(
        "SELECT id, name FROM students",
        con
    )

    con.close()

    faces_data = []
    labels = []

    for _, student in students.iterrows():

        student_id = int(student["id"])

        folder = os.path.join(
            PHOTO_DIR, str(student_id)
        )

        if not os.path.exists(folder):
            continue

        for filename in os.listdir(folder):

            path = os.path.join(folder, filename)

            image = cv2.imread(path)

            if image is None:
                continue

            gray, faces = detect_faces(image)

            if len(faces) == 0:
                continue

            x, y, w, h = max(
                faces,
                key=lambda f: f[2] * f[3]
            )

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face, (200, 200)
            )

            faces_data.append(face)
            labels.append(student_id)

    if len(faces_data) == 0:
        return False, "No usable face photos found."

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    recognizer.train(
        faces_data,
        np.array(labels, dtype=np.int32)
    )

    recognizer.save(MODEL)

    return True, f"Model trained using {len(faces_data)} photos."

# ==========================================
# AUTOMATIC ATTENDANCE DATABASE FUNCTION
# ==========================================

def automatic_attendance(student_id):

    con = connect_db()
    cur = con.cursor()

    now = datetime.now()

    try:

        cur.execute("""
            INSERT INTO attendance(
                student_id,
                attendance_date,
                attendance_time
            )
            VALUES (?, ?, ?)
        """, (
            student_id,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S")
        ))

        con.commit()
        result = "Attendance marked"

    except sqlite3.IntegrityError:

        result = "Already marked today"

    con.close()

    return result

# ==========================================
# LIVE CAMERA PROCESSOR
# ==========================================

class AttendanceProcessor(VideoProcessorBase):

    def __init__(self):

        self.recognizer = None
        self.student_map = {}
        self.streaks = {}
        self.marked = set()
        self.messages = {}
        self.lock = threading.Lock()

        self.load_model()

    def load_model(self):

        if not os.path.exists(MODEL):
            return

        try:

            self.recognizer = (
                cv2.face.LBPHFaceRecognizer_create()
            )

            self.recognizer.read(MODEL)

            con = connect_db()

            students = pd.read_sql_query(
                "SELECT id, name, roll FROM students",
                con
            )

            today_records = pd.read_sql_query(
                """
                SELECT student_id FROM attendance
                WHERE attendance_date = ?
                """,
                con,
                params=(date.today().isoformat(),)
            )

            con.close()

            self.student_map = {
                int(row["id"]): {
                    "name": row["name"],
                    "roll": row["roll"]
                }
                for _, row in students.iterrows()
            }

            self.marked = set(
                today_records["student_id"].astype(int).tolist()
            )

        except Exception:
            self.recognizer = None

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        if self.recognizer is None:

            cv2.putText(
                image,
                "TRAIN MODEL FIRST",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

            return av.VideoFrame.from_ndarray(
                image, format="bgr24"
            )

        gray, faces = detect_faces(image)

        seen = set()

        for x, y, w, h in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face, (200, 200)
            )

            label, confidence = self.recognizer.predict(face)

            if confidence <= 55 and label in self.student_map:

                student = self.student_map[label]

                name = student["name"]
                roll = student["roll"]

                seen.add(label)

                if label not in self.marked:

                    self.streaks[label] = (
                        self.streaks.get(label, 0) + 1
                    )

                    # Require consistent match across frames
                    if self.streaks[label] >= 12:

                        message = automatic_attendance(label)

                        self.messages[label] = message

                        self.marked.add(label)

                if label in self.marked:

                    color = (0, 180, 0)
                    status = self.messages.get(
                        label, "Already marked today"
                    )

                else:

                    color = (0, 200, 255)

                    status = (
                        f"Verifying: {self.streaks.get(label, 0)}/12"
                    )

                display = f"{name} | {roll}"

            else:

                color = (0, 0, 255)
                display = "Unknown Face"
                status = "Not recognized"

            cv2.rectangle(
                image,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                image,
                display,
                (x, y-12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            cv2.putText(
                image,
                status,
                (x, y+h+25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        # Reset streak when face is no longer visible
        for student_id in list(self.streaks.keys()):

            if student_id not in seen:
                self.streaks[student_id] = 0

        cv2.putText(
            image,
            "SMART ATTENDANCE - LIVE",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            image, format="bgr24"
        )

# ==========================================
# LOGIN
# ==========================================

if "login" not in st.session_state:
    st.session_state.login = False

if "model_version" not in st.session_state:
    st.session_state.model_version = 0

st.title("🎓 Smart AI Attendance System")

st.caption(
    "Live Face Recognition | Automatic Attendance"
)

if not st.session_state.login:

    st.subheader("Admin Login")

    username = st.text_input("Username")

    password = st.text_input(
        "Password",
        type="password"
    )

    if st.button("Login", type="primary"):

        if username == ADMIN_USER and password == ADMIN_PASSWORD:

            st.session_state.login = True
            st.rerun()

        else:

            st.error("Invalid username or password.")

    st.stop()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🎓 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Register Student",
        "Train Model",
        "Live Attendance",
        "Attendance Reports"
    ]
)

if st.sidebar.button("Logout"):

    st.session_state.login = False
    st.rerun()

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Attendance Dashboard")

    con = connect_db()

    total = pd.read_sql_query(
        "SELECT COUNT(*) AS total FROM students",
        con
    ).iloc[0]["total"]

    present = pd.read_sql_query(
        """
        SELECT COUNT(*) AS total FROM attendance
        WHERE attendance_date = ?
        """,
        con,
        params=(date.today().isoformat(),)
    ).iloc[0]["total"]

    con.close()

    absent = max(0, total - present)

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Students", int(total))
    c2.metric("Present Today", int(present))
    c3.metric("Absent Today", int(absent))

    st.info(
        "Register students, train the model and open Live Attendance."
    )

# ==========================================
# REGISTER STUDENT
# ==========================================

elif page == "Register Student":

    st.header("👨‍🎓 Student Registration")

    name = st.text_input("Student Name")

    roll = st.text_input("Roll Number")

    photos = st.file_uploader(
        "Upload 3-5 clear face photos",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    st.warning(
        "Use only photos of students who have given permission."
    )

    if st.button("Register Student", type="primary"):

        if not name.strip() or not roll.strip():

            st.error("Enter student name and roll number.")

        elif not photos or len(photos) < 3:

            st.error("Upload at least 3 photos.")

        else:

            success, message = register_student(
                name.strip(),
                roll.strip(),
                photos
            )

            if success:
                st.success(message)
                st.info("Now train the face model.")

            else:
                st.error(message)

# ==========================================
# TRAIN MODEL
# ==========================================

elif page == "Train Model":

    st.header("🧠 Train Face Recognition")

    st.write(
        "Train after registering students. "
        "Stop the live camera before retraining."
    )

    if st.button("Start Training", type="primary"):

        success, message = train_model()

        if success:

            st.session_state.model_version += 1

            st.success(message)

            st.info(
                "Model ready. Open Live Attendance."
            )

        else:

            st.error(message)

# ==========================================
# LIVE AUTOMATIC ATTENDANCE
# ==========================================

elif page == "Live Attendance":

    st.header("📸 Live Automatic Attendance")

    st.info(
        "Start the camera. A registered face must remain "
        "consistently recognized before attendance is recorded."
    )

    st.warning(
        "Educational demo only: face recognition can be fooled "
        "by photographs. Do not use as official attendance proof "
        "without consent, liveness verification and human oversight."
    )

    if not os.path.exists(MODEL):

        st.error("Train the model before starting the camera.")

    else:

        webrtc_streamer(
            key=f"attendance-camera-{st.session_state.model_version}",
            video_processor_factory=AttendanceProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True,
            rtc_configuration={
                "iceServers": [
                    {
                        "urls": [
                            "stun:stun.l.google.com:19302"
                        ]
                    }
                ]
            }
        )

    st.caption(
        "Green = attendance marked/already recorded. "
        "Yellow = verifying. Red = unknown face."
    )

    if st.button("Refresh Attendance Dashboard"):
        st.rerun()

# ==========================================
# ATTENDANCE REPORTS
# ==========================================

elif page == "Attendance Reports":

    st.header("📋 Attendance Reports")

    con = connect_db()

    report = pd.read_sql_query(
        """
        SELECT
            students.name AS Name,
            students.roll AS Roll_Number,
            attendance.attendance_date AS Date,
            attendance.attendance_time AS Time

        FROM attendance

        JOIN students
        ON students.id = attendance.student_id

        ORDER BY attendance.id DESC
        """,
        con
    )

    con.close()

    if report.empty:

        st.info("No attendance records found.")

    else:

        st.dataframe(
            report,
            use_container_width=True
        )

        csv = report.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Attendance CSV",
            data=csv,
            file_name="attendance_report.csv",
            mime="text/csv"
        )

st.sidebar.divider()

st.sidebar.caption(
    "Smart AI Attendance System | Python + OpenCV"
)
