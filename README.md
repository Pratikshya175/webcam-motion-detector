# Webcam Motion Detector

A real-time motion detection tool built with Python and OpenCV. Watches your webcam feed, draws a bounding box around any detected motion, and automatically saves a snapshot when something moves.

## How it works
1. Captures live video from the webcam.
2. Converts each frame to grayscale and blurs it to reduce noise.
3. Compares the current frame to a constantly-adapting baseline ("what the room normally looks like").
4. Flags regions where the difference is significant as motion.
5. Draws a box around motion areas and saves a timestamped snapshot (with a cooldown to avoid spamming saves).

## Setup

```bash
git clone <your-repo-url>
cd webcam-motion-detector
pip install -r requirements.txt
python motion_detector.py
```

Press `q` to quit.

## Configuration
Tweak these values at the top of `motion_detector.py`:
- `MOTION_THRESHOLD` — sensitivity to pixel changes
- `MIN_CONTOUR_AREA` — ignores motion smaller than this (filters out noise)
- `SNAPSHOT_COOLDOWN` — minimum seconds between saved snapshots

## What I learned building this
- Real-time video processing and frame-by-frame comparison with OpenCV
- Using contour detection to isolate regions of change
- Balancing sensitivity vs. false positives (lighting changes, camera noise)
- Working with a continuously-updating baseline instead of a single static reference frame

## Possible extensions
- Email/SMS alert when motion is detected
- Face detection layered on top of motion detection
- Log all motion events with timestamps to a CSV file
- Simple web dashboard to view snapshots remotely
