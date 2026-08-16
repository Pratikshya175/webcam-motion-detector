"""
Webcam Motion Detector
-----------------------
Watches your webcam feed. When it detects meaningful motion,
it draws a box around the moving area and saves a snapshot.

How it works (high level):
1. Read a frame from the webcam.
2. Convert to grayscale + blur it (reduces noise so tiny lighting
   flickers don't get mistaken for motion).
3. Compare it to the very first "baseline" frame.
4. Wherever the difference is big enough, that's motion.
5. Draw boxes around motion areas; save a snapshot with a cooldown
   so it doesn't spam-save 30 images a second.
"""

import cv2
import time
import os

# ---------- Settings you can tweak ----------
MOTION_THRESHOLD = 25       # how different pixels must be to count as "changed"
MIN_CONTOUR_AREA = 2000     # ignore tiny specks of motion (adjust for sensitivity)
SNAPSHOT_COOLDOWN = 5       # seconds between saved snapshots
SNAPSHOT_DIR = "snapshots"
# ----------------------------------------------

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)  # 0 = default webcam

if not cap.isOpened():
    print("Could not access webcam. Check permissions (System Settings > Privacy > Camera).")
    exit()

baseline_frame = None
last_snapshot_time = 0

print("Motion detector running. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Step 1: preprocess — grayscale + blur reduces false positives
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    # Step 2: set the first frame as baseline ("what a still room looks like")
    if baseline_frame is None:
        baseline_frame = gray
        continue

    # Step 3: compute difference between current frame and baseline
    frame_delta = cv2.absdiff(baseline_frame, gray)
    thresh = cv2.threshold(frame_delta, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)  # fills in small gaps

    # Step 4: find the outlines (contours) of the changed regions
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_detected = False

    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue  # too small, ignore (probably noise)

        motion_detected = True
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Step 5: label the frame and save a snapshot (with cooldown)
    status_text = "Motion Detected!" if motion_detected else "No Motion"
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 255) if motion_detected else (0, 255, 0), 2)

    if motion_detected and (time.time() - last_snapshot_time) > SNAPSHOT_COOLDOWN:
        filename = f"{SNAPSHOT_DIR}/motion_{int(time.time())}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Snapshot saved: {filename}")
        last_snapshot_time = time.time()

    cv2.imshow("Motion Detector (press q to quit)", frame)

    # Reset baseline occasionally so gradual lighting changes don't
    # get permanently flagged as "motion"
    baseline_frame = cv2.addWeighted(baseline_frame, 0.95, gray, 0.05, 0)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
