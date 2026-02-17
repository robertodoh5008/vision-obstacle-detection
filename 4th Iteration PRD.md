# 4th Iteration PRD — Multi-Frame Planarity-Based Flat-Object Filter

## Problem Statement
The 3rd iteration's height-score heuristic is a rough approximation that doesn't account for object shape, orientation, or camera angle. It can misclassify small upright obstacles as flat, or large flat objects as obstacles. A more principled approach is needed that directly tests whether a detected object lies on the floor plane, rather than relying on bounding box dimensions as a proxy.

## Solution Overview
Replace the single-frame height-score heuristic with a multi-frame planarity test. For each detected object, extract ORB feature points, track them across frames using optical flow, and compare their actual motion against the motion predicted by the floor-plane homography. If the features move consistently with the floor, the object is flat; if they move differently, it's a real upright obstacle.

## Hardware Setup
Same as previous iterations:
- **Camera:** iPhone (wireless webcam via macOS Continuity Camera) or video file
- **Processing:** MacBook
- **Audio Output:** MacBook speakers or headphones

## What Changed from 3rd Iteration

| Change | Rationale |
|---|---|
| Replaced height-score with planarity test | Geometrically principled — directly tests floor-plane consistency |
| Added ORB feature extraction per detection | Provides trackable points for planarity analysis |
| Added cross-frame LK optical flow for object features | Tracks how object points actually move between frames |
| Added floor-plane homography chaining | Predicts how floor-level points should move |
| Added IoU-based detection matching | Links detections across frames for temporal continuity |
| Added configurable `VIDEO_SOURCE` | Allows testing with video files, not just live webcam |
| Stores per-detection state (`prev_dets`) | Enables multi-frame analysis |

## 4th Iteration Features

### Multi-Frame Planarity Test
- Extracts up to 100 ORB keypoints inside each detection's bounding box
- Tracks features from frame t-1 to frame t using Lucas-Kanade optical flow
- Computes floor-plane homography: `H_floor = inv(H_curr) @ H_prev`
- Projects previous feature positions through the floor homography
- Compares projected positions against actual tracked positions
- Mean reprojection error < 2.5px = FLAT, >= 2.5px = OBST
- Requires minimum 15 successfully tracked features for classification

### IoU-Based Detection Matching
- Matches current-frame detections to previous-frame detections using bounding box IoU
- Minimum IoU threshold of 0.3 for a valid match
- Transfers planarity classification from matched previous detection
- Unmatched detections default to obstacle (conservative for safety)

### Configurable Video Source
- `VIDEO_SOURCE` variable at line 11 allows switching between webcam (0) and video files
- Enables offline testing and evaluation without live camera

### All Previous Features Retained
- Automatic floor quad detection with fallback trapezoid
- Lucas-Kanade optical flow for floor corner tracking
- Homography-based distance estimation
- Audio alerts with debounce (3 frames) and cooldown (1.5s)
- Warp overlay visualization
- Bird's-eye view inset
- Auto-reinitialization on tracking loss

## Functional Requirements

| ID | Requirement | Status |
|---|---|---|
| FR-1 | System shall capture video from webcam or video file | Implemented |
| FR-2 | System shall automatically detect the floor region | Implemented |
| FR-3 | System shall track floor corners using optical flow | Implemented |
| FR-4 | System shall detect objects using YOLOv8 | Implemented |
| FR-5 | System shall extract ORB features inside each detection bounding box | Implemented |
| FR-6 | System shall track object features across frames using optical flow | Implemented |
| FR-7 | System shall compute floor-plane homography between consecutive frames | Implemented |
| FR-8 | System shall classify objects as FLAT or OBST based on reprojection error | Implemented |
| FR-9 | System shall match detections across frames using IoU | Implemented |
| FR-10 | System shall suppress alerts for FLAT-classified objects | Implemented |
| FR-11 | System shall play audio alert for OBST objects within 2.0m | Implemented |
| FR-12 | System shall debounce alerts (3 frames) and enforce 1.5s cooldown | Implemented |

## Non-Functional Requirements

| ID | Requirement | Notes |
|---|---|---|
| NFR-1 | Planarity test should run in real-time | ORB extraction + LK tracking are lightweight |
| NFR-2 | Classification should be more accurate than height-score heuristic | Geometrically principled test vs. rough proxy |
| NFR-3 | System should default to obstacle when planarity is undetermined | Conservative approach for safety |
| NFR-4 | System should handle detection ID loss gracefully | IoU matching with 0.3 threshold |

## Current Limitations
- **Requires two frames minimum:** Planarity classification is unavailable on the first frame a new object appears (defaults to obstacle)
- **Texture-dependent:** ORB needs sufficient texture on the object to extract features — uniform-colored objects may not get enough keypoints
- **IoU matching fragility:** Fast-moving objects or objects that change size rapidly may fail IoU matching
- **Computational cost:** Higher than height-score heuristic — ORB extraction + optical flow per detection per frame
- **Floor-plane assumption:** The planarity test assumes the floor is a single plane; stepped or sloped floors could cause misclassification
- **Memory usage:** Stores grayscale frame copy per detection for optical flow tracking
- **All limitations from previous iterations still apply** (edge detection dependency, COCO classes only, macOS only, no directional guidance)

## Future Iterations
- Semantic segmentation for floor detection instead of edge-based heuristic
- Depth sensor integration for direct 3D obstacle analysis
- Mobile deployment for standalone use
- Directional audio cues (left/right/stop)
- Temporal smoothing of FLAT/OBST labels across multiple frames
- Adaptive planarity threshold based on scene complexity
- Multi-object priority ranking (closest obstacle first)
