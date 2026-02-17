# 3rd Iteration PRD — Height-Score Flat-Object Filter

## Problem Statement
The 2nd iteration treats all YOLO detections equally — any object inside the corridor and within the alert distance triggers a warning. This causes false alerts for flat objects lying on the floor (papers, mats, floor stickers, shadows detected as objects) that don't pose a real collision risk to the user. These false positives reduce trust in the system and cause alert fatigue.

## Solution Overview
Add a simple single-frame heuristic that estimates whether a detected object is flat on the floor or an upright obstacle. The heuristic multiplies the bounding box height (in pixels) by the object's forward distance (in meters) to produce a "height score." Objects with a low height score are classified as flat and excluded from alerting.

## Hardware Setup
Same as previous iterations:
- **Camera:** iPhone (wireless webcam via macOS Continuity Camera)
- **Processing:** MacBook
- **Audio Output:** MacBook speakers or headphones

## What Changed from 2nd Iteration

| Change | Rationale |
|---|---|
| Added height-score flat-object filter | Reduces false alerts from flat floor objects |
| Alert distance increased to 2.0m (was 1.0m) | Wider detection range now viable with fewer false positives |
| Added `[FLAT]`/`[OBST]` labels on detections | User can see how the system classifies each object |
| Cyan footpoint color for flat objects | Visual distinction between filtered and alerting objects |

## 3rd Iteration Features

### Height-Score Flat-Object Filter
- Computes `height_score = bounding_box_height_px * forward_distance_m`
- If score < 180.0: object classified as `[FLAT]`, no alert triggered
- If score >= 180.0: object classified as `[OBST]`, alert logic applies
- Single-frame computation — no cross-frame tracking needed
- Minimal computational overhead

### All Previous Features Retained
- Automatic floor quad detection (edge detection + fallback trapezoid)
- Lucas-Kanade optical flow corner tracking
- Homography-based distance estimation
- Audio alerts with debounce (3 frames) and cooldown (1.5s)
- Warp overlay visualization
- Bird's-eye view inset

## Functional Requirements

| ID | Requirement | Status |
|---|---|---|
| FR-1 | System shall capture live video from iPhone via Continuity Camera | Implemented |
| FR-2 | System shall automatically detect the floor region | Implemented |
| FR-3 | System shall track floor corners using optical flow | Implemented |
| FR-4 | System shall detect objects using YOLOv8 | Implemented |
| FR-5 | System shall estimate real-world distance to objects | Implemented |
| FR-6 | System shall classify objects as FLAT or OBST using height-score heuristic | Implemented |
| FR-7 | System shall suppress alerts for FLAT-classified objects | Implemented |
| FR-8 | System shall display `[FLAT]`/`[OBST]` labels on detections | Implemented |
| FR-9 | System shall play audio alert for OBST objects within 2.0m | Implemented |
| FR-10 | System shall debounce alerts (3 frames) and enforce 1.5s cooldown | Implemented |

## Non-Functional Requirements

| ID | Requirement | Notes |
|---|---|---|
| NFR-1 | Flat-object filter should add negligible latency | Single multiplication + comparison per detection |
| NFR-2 | False positive rate should decrease compared to 2nd iteration | Height-score filters most flat objects |
| NFR-3 | System should not miss real obstacles | Threshold tuned conservatively (180.0) |

## Current Limitations
- **Heuristic is approximate:** The height-score is a rough proxy for real-world height — it doesn't account for object shape, orientation, or camera angle variations
- **Threshold requires tuning:** The 180.0 threshold may not generalize across different environments, camera heights, or object types
- **Single-frame only:** No temporal consistency — the same object could flip between FLAT and OBST across frames
- **Small upright objects may be filtered:** A small but real obstacle (e.g., a low stool) close to the camera could have a low height score and be incorrectly classified as FLAT
- **All limitations from 2nd iteration still apply** (edge detection dependency, flat ground assumption, optical flow drift, COCO classes only, macOS only)

## Future Iterations
- Multi-frame planarity test using feature tracking to geometrically verify if an object moves with the floor plane
- Temporal smoothing of FLAT/OBST classifications
- Adaptive threshold based on camera height and angle
- Depth sensor integration for direct height measurement
