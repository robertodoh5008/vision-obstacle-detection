# 4th Iteration — Multi-Frame Planarity-Based Flat-Object Filter

## Project Overview
The 4th iteration replaces the simple height-score heuristic from the 3rd iteration with a geometrically rigorous multi-frame planarity test. Instead of guessing whether an object is flat based on bounding box height, it tracks feature points on each detected object across frames and tests whether those points move consistently with the floor plane. Objects whose features follow the floor's motion are classified as flat; objects that don't are real upright obstacles.

## What Changed from 3rd Iteration
| Aspect | 3rd Iteration | 4th Iteration |
|---|---|---|
| Flat filter method | Height-score heuristic (single frame) | Multi-frame planarity test (ORB + optical flow + homography) |
| Feature extraction | None | ORB keypoints (100 features) extracted per detection |
| Cross-frame tracking | None | LK optical flow tracks object features frame-to-frame |
| Detection matching | None | IoU-based matching links detections across frames |
| Floor-plane test | N/A | Reprojection error against floor homography |
| Flat threshold | `FLAT_HEIGHT_SCORE_THRESH = 180.0` | `PLANARITY_FLAT_THRESH_PX = 2.5` (pixels reprojection error) |
| Video source | Webcam (`0`) | Configurable `VIDEO_SOURCE` variable |
| State across frames | None | `prev_dets` stores bboxes, ORB points, grayscale per detection |

## Tech Stack
Same as previous iterations plus:
- **ORB Feature Detector:** `cv2.ORB_create(nfeatures=100)` for extracting keypoints inside bounding boxes

## File Structure
```
Code/
├── 4th Iteration live.py      # Main application script
├── yolov8n.pt                 # YOLOv8 nano pretrained model (shared)
└── warning.wav                # Audio alert file (shared)
```

## How to Run
```bash
python "4th Iteration live.py"
```
To use a video file instead of the webcam, change `VIDEO_SOURCE` at line 11.

### Key Commands
- **R** — Reinitialize floor detection (also clears tracked detections)
- **O** — Toggle warp overlay
- **Q** — Quit

## Architecture

### Multi-Frame Planarity Test Pipeline
Each frame, the system performs these steps:

#### Step 1: Floor-Plane Homography Chain
- `H_prev_img2world` (previous frame's image-to-world homography) is stored
- `H_img2world` (current frame's) is computed as usual
- The floor-plane motion homography is: `H_floor = inv(H_img2world) @ H_prev_img2world`
- This maps points from the previous frame to the current frame *as if they were on the floor*

#### Step 2: Track Previous Detection Features
- For each detection from the previous frame (`prev_dets`):
  - ORB keypoints were extracted inside the bounding box and stored
  - LK optical flow tracks these points from frame t-1 to frame t
  - Minimum 15 successfully tracked features required (`MIN_PLANAR_FEATURES`)

#### Step 3: Planarity Classification
- The floor homography predicts where each feature *would* move if it were on the floor
- The actual tracked positions are compared against these predictions
- Mean reprojection error is computed
- If error < 2.5px (`PLANARITY_FLAT_THRESH_PX`): object is `[FLAT]` (moves with floor)
- If error >= 2.5px: object is `[OBST]` (moves differently from floor)

#### Step 4: IoU Matching
- Current frame detections are matched to previous frame detections using bounding box IoU
- Minimum IoU of 0.3 required to transfer the planarity classification
- Unmatched detections default to `None` (treated as obstacles for safety)

#### Step 5: State Update
- Current detections, their ORB features, and the grayscale frame are stored for the next iteration

### Helper Functions
- `bbox_iou(a, b)`: Computes intersection-over-union between two bounding boxes
- `footpoint_xyxy()`: Extracts bottom-center point of bounding box
- `auto_floor_quad()`: Same edge-detection-based floor finding as 2nd/3rd iteration

### Configuration Constants
| Constant | Default | Description |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.35 | Minimum YOLO detection confidence |
| `VIDEO_SOURCE` | 0 | Camera index or video file path |
| `CALIB_LEN_M` | 3.0m | World rectangle length (forward) |
| `CALIB_WID_M` | 1.5m | World rectangle width (lateral) |
| `ALERT_DIST_M` | 2.0m | Forward distance alert threshold |
| `PLANARITY_FLAT_THRESH_PX` | 2.5px | Mean reprojection error threshold for flat classification |
| `MIN_PLANAR_FEATURES` | 15 | Minimum tracked features needed for planarity test |
| `FRAMES_NEEDED` | 3 | Consecutive frames before alert |
| `ALERT_COOLDOWN_S` | 1.5s | Minimum time between alerts |
| `OVERLAY_ALPHA` | 0.35 | Warp overlay blend strength |
| `INSET_SCALE_PX_PER_M` | 120 | Bird's-eye inset resolution |
