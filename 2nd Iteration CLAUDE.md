# 2nd Iteration — Vision-Based Obstacle Detection (Zero-Click)

## Project Overview
The 2nd iteration of the vision-based obstacle detection system eliminates the manual calibration requirement from the 1st iteration. Instead of requiring users to click floor points and define corridor boundaries, the system automatically detects the floor region using edge detection and tracks it in real-time using optical flow. This makes the app truly zero-click — just run and go.

## What Changed from 1st Iteration
| Aspect | 1st Iteration | 2nd Iteration |
|---|---|---|
| Floor calibration | Manual (click 4 points) | Automatic (edge detection + fallback trapezoid) |
| Corridor selection | Manual (click 4 boundary points) | Not needed (uses world rectangle bounds directly) |
| Corner tracking | None (static calibration) | Lucas-Kanade optical flow |
| Persistent calibration | JSON files saved/loaded | None — recalculates each session |
| Alert distance | 2.0m | 1.0m |
| Alert cooldown | 2.0s | 1.5s |
| Visual feedback | Corridor outline only | Warped reference frame overlay + corridor outline |
| Recovery from drift | Not handled | Auto-reinitializes when tracking is lost |

## Tech Stack
- **Language:** Python 3 (Anaconda)
- **Object Detection:** YOLOv8 nano (`yolov8n.pt`) via `ultralytics`
- **Computer Vision:** OpenCV (`cv2`) — Canny edge detection, Hough lines, Lucas-Kanade optical flow, homography
- **Camera:** iPhone as wireless webcam via macOS Continuity Camera
- **Audio:** macOS `afplay` for WAV playback
- **Platform:** macOS (Apple Silicon)

## File Structure
```
Code/
├── 2nd Iteration live.py      # Main application script
├── yolov8n.pt                 # YOLOv8 nano pretrained model (shared)
└── warning.wav                # Audio alert file (shared)
```
No JSON calibration files are generated — everything is computed at runtime.

## How to Run

### Prerequisites
1. Install dependencies: `pip install ultralytics opencv-python numpy`
2. Ensure iPhone and MacBook are on the same network with Continuity Camera enabled

### Running
```bash
python "2nd Iteration live.py"
```
No calibration steps needed — the system auto-detects the floor and starts immediately.

### Key Commands (in the OpenCV window)
- **R** — Reinitialize floor detection (reset optical flow tracking)
- **O** — Toggle warp overlay on/off
- **Q** — Quit

## Architecture

### Automatic Floor Quad Detection (`auto_floor_quad`)
1. Takes the bottom 60% of the frame as a region of interest
2. Applies Gaussian blur + Canny edge detection
3. Finds near-vertical lines using probabilistic Hough transform
4. Selects the leftmost and rightmost vertical lines as corridor boundaries
5. Extends lines to frame top/bottom to form a quadrilateral
6. **Fallback:** If edge detection fails, uses a default trapezoid (18%-82% width at bottom, 30%-70% at mid-height)

### Optical Flow Tracking
- Lucas-Kanade sparse optical flow tracks the 4 floor quad corners frame-to-frame
- Parameters: 21x21 window, 3 pyramid levels, 30 iterations
- If all 4 points are tracked successfully, the quad updates smoothly
- If tracking is lost (fewer than 4 points tracked), the system auto-reinitializes

### Homography Recomputation
- Every frame, a new homography is computed from the tracked quad corners to the world rectangle (3m x 1.5m)
- Uses RANSAC with 3.0px reprojection threshold
- The homography maps image pixels to real-world meter coordinates

### Warp Overlay
- The reference frame (t0, captured at initialization) is warped into the current view using the inverse homography
- Blended at 35% opacity (`OVERLAY_ALPHA`) for visual feedback
- Helps the user see how the perspective transform is behaving

### Alert Logic
Same debounce/cooldown pattern as 1st iteration but with tighter thresholds:
1. YOLO detects objects, footpoints projected to world coordinates
2. If footpoint is within the world rectangle (0-3m forward, 0-1.5m lateral) AND within 1.0m ahead: danger
3. 3 consecutive frames required before alert fires
4. 1.5-second cooldown between alerts

### Configuration Constants
| Constant | Default | Description |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.35 | Minimum YOLO detection confidence |
| `CALIB_LEN_M` | 3.0m | World rectangle length (forward) |
| `CALIB_WID_M` | 1.5m | World rectangle width (lateral) |
| `ALERT_DIST_M` | 1.0m | Forward distance alert threshold |
| `FRAMES_NEEDED` | 3 | Consecutive frames before alert |
| `ALERT_COOLDOWN_S` | 1.5s | Minimum time between alerts |
| `OVERLAY_ALPHA` | 0.35 | Warp overlay blend strength |
| `INSET_SCALE_PX_PER_M` | 120 | Bird's-eye inset resolution |
| `N_STEP` | 30 | Frame counter (tracking epoch length) |
