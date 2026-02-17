# 3rd Iteration — Height-Score Flat-Object Filter

## Project Overview
The 3rd iteration adds a simple flat-object filter to address false alerts triggered by objects lying flat on the floor (e.g., papers, mats, floor markings). It uses a single-frame height-score heuristic to distinguish between real upright obstacles and flat objects that don't pose a collision risk.

## What Changed from 2nd Iteration
| Aspect | 2nd Iteration | 3rd Iteration |
|---|---|---|
| Flat-object filtering | None — all detections treated equally | Height-score heuristic filters flat objects |
| Alert distance | 1.0m | 2.0m (reverted to wider range) |
| Detection labels | No classification labels | `[FLAT]` and `[OBST]` labels on detections |
| Flat object visualization | N/A | Cyan footpoint for flat objects |

Everything else (auto floor detection, optical flow tracking, warp overlay, bird's-eye inset, debounce/cooldown) remains the same as the 2nd iteration.

## Tech Stack
Same as 2nd iteration:
- Python 3, OpenCV, YOLOv8 nano (`ultralytics`), NumPy
- iPhone via macOS Continuity Camera
- macOS `afplay` for audio alerts

## File Structure
```
Code/
├── 3rd Iteration live.py      # Main application script
├── yolov8n.pt                 # YOLOv8 nano pretrained model (shared)
└── warning.wav                # Audio alert file (shared)
```

## How to Run
```bash
python "3rd Iteration live.py"
```

### Key Commands
- **R** — Reinitialize floor detection
- **O** — Toggle warp overlay
- **Q** — Quit

## Architecture

### Height-Score Flat-Object Filter
The core addition in this iteration. For each detection that is inside the corridor and within the alert distance:

1. Compute bounding box height in pixels: `box_h = y2 - y1`
2. Compute height score: `height_score = box_h * forward_distance_meters`
3. If `height_score < FLAT_HEIGHT_SCORE_THRESH` (default 180.0): classify as `[FLAT]`, skip alerting
4. Otherwise: classify as `[OBST]`, trigger alert logic

**Intuition:** A real upright obstacle (person, chair) has a large bounding box height that scales with its distance. A flat-on-floor object (paper, mat) has a very small bounding box height regardless of distance. Multiplying height by distance normalizes for perspective, making it a rough proxy for real-world height.

### Visual Indicators
- **Red footpoint** + `[OBST]` label: real obstacle in danger zone
- **Cyan footpoint** + `[FLAT]` label: flat object filtered out
- **Yellow footpoint**: in corridor but beyond alert distance

### Configuration Constants
| Constant | Default | Description |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.35 | Minimum YOLO detection confidence |
| `CALIB_LEN_M` | 3.0m | World rectangle length (forward) |
| `CALIB_WID_M` | 1.5m | World rectangle width (lateral) |
| `ALERT_DIST_M` | 2.0m | Forward distance alert threshold |
| `FLAT_HEIGHT_SCORE_THRESH` | 180.0 | Height score below this = flat object |
| `FRAMES_NEEDED` | 3 | Consecutive frames before alert |
| `ALERT_COOLDOWN_S` | 1.5s | Minimum time between alerts |
| `OVERLAY_ALPHA` | 0.35 | Warp overlay blend strength |
| `INSET_SCALE_PX_PER_M` | 120 | Bird's-eye inset resolution |
