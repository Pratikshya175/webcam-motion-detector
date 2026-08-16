"""
Webcam Motion Detector
-----------------------
Watches your webcam feed. When it detects meaningful motion,
it draws a box around the moving area and saves a snapshot.
"""

import cv2
import time
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from dotenv import load_dotenv

load_dotenv()

# ---------- Settings you can tweak ----------
MOTION_THRESHOLD = 25
MIN_CONTOUR_AREA = 2000
SNAPSHOT_COOLDOWN = 5
SNAPSHOT_DIR = "snapshots"

# ---------- Email alert settings (loaded from .env, not hardcoded) ----------
ENABLE_EMAIL_ALERTS = True
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_APP_PASSWORD = os.getenv("SENDER_APP_PASSWORD")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")
EMAIL_COOLDOWN = 60
# ----------------------------------------------

os.makedirs(SNAPSHOT_DIR, exist_ok=True)


def send_email_alert(image_path):
    """Sends an email with the motion snapshot attached."""
    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = "Motion Detected!"

        body = MIMEText("Motion was detected. See attached snapshot.")
        msg.attach(body)

        with open(image_path, "rb") as f:
            img = MIMEImage(f.read())
            img.add_header("Content-Disposition", "attachment", filename=os.path.basename(image_path))
            msg.attach(img)

        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
            server.send_message(msg)

        print("Email alert sent.")
    except Exception as e:
        print(f"Failed to send email alert: {e}")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not access webcam. Check permissions (System Settings > Privacy > Camera).")
    exit()

baseline_frame = None
last_snapshot_time = 0
last_email_time = 0

print("Motion detector running. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if baseline_frame is None:
        baseline_frame = gray
        continue

    frame_delta = cv2.absdiff(baseline_frame, gray)
    thresh = cv2.threshold(frame_delta, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_detected = False

    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        motion_detected = True
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    status_text = "Motion Detected!" if motion_detected else "No Motion"
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 255) if motion_detected else (0, 255, 0), 2)

    if motion_detected and (time.time() - last_snapshot_time) > SNAPSHOT_COOLDOWN:
        filename = f"{SNAPSHOT_DIR}/motion_{int(time.time())}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Snapshot saved: {filename}")
        last_snapshot_time = time.time()

        if ENABLE_EMAIL_ALERTS and (time.time() - last_email_time) > EMAIL_COOLDOWN:
            send_email_alert(filename)
            last_email_time = time.time()

    cv2.imshow("Motion Detector (press q to quit)", frame)

    baseline_frame = cv2.addWeighted(baseline_frame, 0.95, gray, 0.05, 0)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
