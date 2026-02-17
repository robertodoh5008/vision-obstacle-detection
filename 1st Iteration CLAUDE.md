# 1st Iteration — Vision-Based Obstacle Detection

## Project Overview
A thesis research prototype and accessibility aid that detects obstacles in a visually impaired user's walking path using real-time computer vision. The system estimates real-world distances via homography and issues audio warnings when obstacles are dangerously close.

## Tech Stack
- **Language:** Python 3 (Anaconda)
- **Object Detection:** YOLOv8 nano (`yolov8n.pt`) via `ultralytics`
- **Computer Vision:** OpenCV (`cv2`)
- **Camera:** iPhone used as a wireless webcam via macOS Continuity Camera
- **Audio:** macOS `afplay` for WAV playback
- **Platform:** macOS (Apple Silicon)

## File Structure
```
Code/
├── 1st Iteration live.py      # Main application script
├── yolov8n.pt                 # YOLOv8 nano pretrained model
├── warning.wav                # Audio alert file
├── homography.json            # Saved homography calibration (auto-generated)
└── corridor_lines_img.json    # Saved corridor boundary lines (auto-generated)
```

## How to Run

### Prerequisites
1. Install dependencies: `pip install ultralytics opencv-python numpy`
2. Ensure iPhone and MacBook are on the same network with Continuity Camera enabled
3. The iPhone should appear as the default camera (device index 0)

### Running
```bash
python "1st Iteration live.py"
```

### Key Commands (in the OpenCV window)
- **C** — Calibrate homography (click 4 floor corners clockwise, press Enter)
- **S** — Select corridor boundaries (click 2 points for left line, 2 for right line, press Enter)
- **Q** — Quit
- **Backspace** — Undo last click (during calibration or corridor selection)

### First-Time Setup
1. Run the script and press **C** to calibrate
2. Click 4 points on the floor forming a known rectangle (default: 3m x 1.5m)
3. Press **S** to define the walking corridor boundaries
4. Obstacles within the corridor and within 2m ahead will trigger audio alerts

## Architecture

### Homography Calibration
User clicks 4 floor points that form a real-world rectangle (3m x 1.5m by default). These are mapped to world coordinates using `cv2.findHomography`, enabling pixel-to-meter conversion.

### Corridor Selection
User defines left and right boundary lines in the camera image. These are extended to the frame edges to form a quadrilateral, then projected to world coordinates via the homography matrix.

### Alert Logic
1. YOLO detects objects and extracts footpoints (bottom-center of bounding box)
2. Footpoints are projected to world coordinates via the homography
3. If a footpoint is inside the corridor, within 2m ahead, and within the lateral margin:
   - A hit streak counter increments
   - After 3 consecutive frames (`FRAMES_NEEDED`), an audio alert plays
   - A 2-second cooldown (`ALERT_COOLDOWN_S`) prevents repeated alerts

### Configuration Constants
| Constant | Default | Description |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.35 | Minimum YOLO detection confidence |
| `CALIB_LEN_M` | 3.0m | Calibration rectangle length |
| `CALIB_WID_M` | 1.5m | Calibration rectangle width |
| `ALERT_DIST_M` | 2.0m | Forward distance alert threshold |
| `FRAMES_NEEDED` | 3 | Consecutive frames before alert |
| `ALERT_COOLDOWN_S` | 2.0s | Minimum time between alerts |
