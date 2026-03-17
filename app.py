import cv2
import numpy as np
import database
import datetime
import threading
import requests
import time
from flask import Flask, render_template, Response, request, jsonify

app = Flask(__name__)

# --- Configurable Webhook URL ---
# Replace this placeholder with your actual n8n webhook URL
N8N_WEBHOOK_URL = "http://replace-with-your-n8n-url/webhook/face-attendance"

# --- Global Variables ---
camera = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()
users = {}
model_trained = False

latest_frame = None
latest_frame_lock = threading.Lock()

def load_known_faces():
    global users, model_trained, recognizer
    faces, ids, db_users = database.get_training_data()
    users = db_users
    if len(faces) > 0:
        recognizer.train(faces, np.array(ids))
        model_trained = True
    else:
        model_trained = False

# Initial face loading
load_known_faces()

def grab_frames():
    """Background thread to continuously grab frames from camera."""
    global latest_frame
    while True:
        success, frame = camera.read()
        if success:
            with latest_frame_lock:
                latest_frame = frame.copy()
        time.sleep(0.01)

# Start background thread for camera reading
threading.Thread(target=grab_frames, daemon=True).start()

def send_n8n_webhook(name):
    """Sends a POST request to the n8n webhook."""
    try:
        payload = {"name": name, "timestamp": datetime.datetime.now().isoformat()}
        response = requests.post(N8N_WEBHOOK_URL, json=payload, timeout=5)
        response.raise_for_status()
        print(f"Successfully sent webhook for {name}")
    except requests.exceptions.RequestException as e:
        # Ignore errors for placeholder URLs or network issues
        print(f"Failed to send webhook for {name}: {e}")

def create_generator():
    global users, model_trained, recognizer, latest_frame
    
    while True:
        with latest_frame_lock:
            if latest_frame is None:
                time.sleep(0.05)
                continue
            frame = latest_frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            name = "Unknown"
            color = (0, 0, 255) # Red
            
            if model_trained:
                face_roi = gray[y:y+h, x:x+w]
                user_id, confidence = recognizer.predict(face_roi)
                
                if confidence < 80:
                    name = users.get(user_id, "Unknown")
                    color = (0, 255, 0) # Green
                    
                    # Log attendance and optionally trigger webhook
                    logged = database.log_attendance(user_id)
                    if logged:
                        # Run webhook in a separate thread so it doesn't block the video stream
                        threading.Thread(target=send_n8n_webhook, args=(name,)).start()

            # Drawing
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y + h), (x + w, y + h + 35), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (x + 6, y + h + 25), font, 0.7, (255, 255, 255), 1)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Delay slightly to prevent high CPU usage
        time.sleep(0.05)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(create_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register', methods=['POST'])
def register():
    name = request.form.get('name')
    if not name:
        return jsonify({"status": "error", "message": "Name is required"}), 400
        
    with latest_frame_lock:
        if latest_frame is None:
            return jsonify({"status": "error", "message": "Failed to capture image"}), 500
        frame = latest_frame.copy()
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
    
    if len(faces) == 0:
         return jsonify({"status": "error", "message": "No face detected"}), 400
    if len(faces) > 1:
         return jsonify({"status": "error", "message": "Multiple faces detected"}), 400
         
    x, y, w, h = faces[0]
    face_img = gray[y:y+h, x:x+w]
    
    database.add_user(name, face_img)
    load_known_faces()
    
    return jsonify({"status": "success", "message": f"User '{name}' registered successfully!"})

@app.route('/logs')
def get_logs():
    # Fetch today's logs based on 7 AM reset
    conn = database.get_connection()
    cursor = conn.cursor()
    
    now = datetime.datetime.now()
    if now.hour < 7:
        day_start = now - datetime.timedelta(days=1)
    else:
        day_start = now
        
    start_str = day_start.replace(hour=7, minute=0, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
    end_str = (day_start + datetime.timedelta(days=1)).replace(hour=6, minute=59, second=59, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute("""
        SELECT users.name, attendance.timestamp 
        FROM attendance 
        JOIN users ON attendance.user_id = users.id
        WHERE timestamp >= ? AND timestamp <= ?
        ORDER BY timestamp DESC
    """, (start_str, end_str))
    
    rows = cursor.fetchall()
    conn.close()
    
    logs = [{"name": row[0], "timestamp": row[1]} for row in rows]
    return jsonify(logs)

if __name__ == '__main__':
    # Run on 0.0.0.0 to make it accessible across the local network
    app.run(host='0.0.0.0', port=5000, threaded=True)
