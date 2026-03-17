import sqlite3
import numpy as np
import io
import datetime
import cv2

DB_NAME = "attendance.db"

def adapt_array(arr):
    is_success, buffer = cv2.imencode(".png", arr)
    return sqlite3.Binary(buffer)

def convert_array(text):
    nparr = np.frombuffer(text, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

def get_connection():
    return sqlite3.connect(DB_NAME)

def initialize_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            image_data BLOB NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    
    conn.commit()
    conn.close()

def add_user(name, face_image):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO users (name) VALUES (?)", (name,))
    user_id = cursor.lastrowid
    
    cursor.execute("INSERT INTO training_data (user_id, image_data) VALUES (?, ?)", 
                   (user_id, adapt_array(face_image)))
        
    conn.commit()
    conn.close()

def get_training_data():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, image_data FROM training_data")
    rows = cursor.fetchall()
    
    faces = []
    ids = []
    for row in rows:
        ids.append(row[0])
        faces.append(convert_array(row[1]))
        
    cursor.execute("SELECT id, name FROM users")
    user_rows = cursor.fetchall()
    users = {row[0]: row[1] for row in user_rows}
    
    conn.close()
    return faces, ids, users

def log_attendance(user_id):
    conn = get_connection()
    cursor = conn.cursor()
    
    now = datetime.datetime.now()
    
    # If the current time is before 7 AM, the "attendance day" started yesterday at 7 AM
    if now.hour < 7:
        day_start = now - datetime.timedelta(days=1)
    else:
        day_start = now
        
    start_str = day_start.replace(hour=7, minute=0, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
    end_str = (day_start + datetime.timedelta(days=1)).replace(hour=6, minute=59, second=59, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute("""
        SELECT COUNT(*) FROM attendance 
        WHERE user_id = ? AND timestamp >= ? AND timestamp <= ?
    """, (user_id, start_str, end_str))
    
    count = cursor.fetchone()[0]
    
    if count == 0:
        cursor.execute("INSERT INTO attendance (user_id) VALUES (?)", (user_id,))
        conn.commit()
        logged = True
    else:
        logged = False
        
    conn.close()
    return logged

initialize_db()
