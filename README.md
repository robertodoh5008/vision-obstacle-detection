# Vision-Based Obstacle Detection

A real-time obstacle detection system for visually impaired users, built as a thesis research prototype. The system uses an iPhone as a wireless webcam (via macOS Continuity Camera), runs YOLOv8 object detection on a MacBook, estimates real-world distances using homography, and delivers audio alerts when obstacles enter the user's walking path.

## Iterations

The project evolves across 4 iterations, each addressing limitations of the previous one:

### 1st Iteration — Manual Calibration
- User clicks 4 floor points to calibrate homography and defines corridor boundaries manually
- YOLOv8 detects objects; footpoints projected to world coordinates for distance estimation
- Audio alerts when obstacles are within 2.0m in the corridor
- Calibration persisted to JSON files

### 2nd Iteration — Zero-Click Auto Floor Detection
- Replaces manual calibration with automatic floor quad detection (Canny edges + Hough lines)
- Lucas-Kanade optical flow tracks floor corners frame-to-frame
- No user interaction needed — just run and go
- Auto-reinitializes when tracking is lost

### 3rd Iteration — Height-Score Flat-Object Filter
- Adds a simple heuristic to filter out flat floor objects (papers, mats) that cause false alerts
- `height_score = bounding_box_height * forward_distance` — low score = flat, skip alert
- Single-frame computation, minimal overhead

### 4th Iteration — Multi-Frame Planarity Test
- Replaces the height-score heuristic with a geometrically rigorous planarity test
- Extracts ORB features per detection, tracks them across frames with optical flow
- Tests if object features move consistently with the floor-plane homography
- Mean reprojection error < 2.5px = flat on floor, otherwise real obstacle

## Tech Stack

- **Language:** Python 3
- **Object Detection:** YOLOv8 nano via [ultralytics](https://github.com/ultralytics/ultralytics)
- **Computer Vision:** OpenCV (homography, optical flow, edge detection, ORB)
- **Camera:** iPhone via macOS Continuity Camera
- **Audio:** macOS `afplay`
- **Platform:** macOS (Apple Silicon)

## Setup

### Prerequisites
```bash
pip install ultralytics opencv-python numpy
```

### Hardware
1. iPhone and MacBook on the same network
2. Enable Continuity Camera (macOS 13+)
3. The iPhone appears as the default webcam (device index 0)

### Running
```bash
# Pick any iteration:
python "1st Iteration live.py"
python "2nd Iteration live.py"
python "3rd Iteration live.py"
python "4th Iteration live.py"
```

### Key Commands
| Key | 1st Iteration | 2nd–4th Iterations |
|-----|--------------|-------------------|
| **C** | Calibrate homography | — |
| **S** | Select corridor lines | — |
| **R** | — | Reinitialize floor detection |
| **O** | — | Toggle warp overlay |
| **Q** | Quit | Quit |

## Project Structure
```
├── 1st Iteration live.py          # Manual calibration + corridor selection
├── 1st Iteration CLAUDE.md        # Technical context for 1st iteration
├── 1st Iteration PRD.md           # Product requirements for 1st iteration
├── 2nd Iteration live.py          # Zero-click auto floor detection
├── 2nd Iteration CLAUDE.md
├── 2nd Iteration PRD.md
├── 3rd Iteration live.py          # Height-score flat-object filter
├── 3rd Iteration CLAUDE.md
├── 3rd Iteration PRD.md
├── 4th Iteration live.py          # Multi-frame planarity test
├── 4th Iteration CLAUDE.md
├── 4th Iteration PRD.md
├── yolov8n.pt                     # YOLOv8 nano model
├── warning.wav                    # Audio alert file
└── README.md
```

## License

This project is part of a thesis research effort. All rights reserved.
