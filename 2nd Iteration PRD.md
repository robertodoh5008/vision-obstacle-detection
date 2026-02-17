# 2nd Iteration PRD — Vision-Based Obstacle Detection (Zero-Click)

## Problem Statement
The 1st iteration required users to manually calibrate the homography (click 4 floor points) and define corridor boundaries (click 4 more points) before the system could detect obstacles. For a visually impaired user, this manual calibration step is a significant usability barrier — it requires visual precision and understanding of the camera's perspective. The system needs to work immediately upon launch with no user interaction.

## Solution Overview
Replace manual calibration with automatic floor region detection using computer vision techniques (edge detection + Hough line transform) and maintain the calibration over time using Lucas-Kanade optical flow tracking. The system auto-initializes when launched and auto-recovers when tracking is lost, achieving a fully zero-click experience.

## Hardware Setup
Same as 1st iteration:
- **Camera:** iPhone (wireless webcam via macOS Continuity Camera)
- **Processing:** MacBook (all CV and detection logic)
- **Connection:** iPhone streams to MacBook over local network via Continuity Camera
- **Audio Output:** MacBook speakers or headphones

## What Changed from 1st Iteration

| Change | Rationale |
|---|---|
| Automatic floor quad detection | Removes need for manual calibration clicks |
| Optical flow corner tracking | Maintains calibration as camera/scene shifts slightly |
| Auto-reinitialization on tracking loss | Ensures system recovers without user intervention |
| Removed corridor line selection | Simplifies UX; uses world rectangle bounds directly |
| Removed persistent JSON calibration | No longer needed since calibration is automatic |
| Reduced alert distance to 1.0m | Tighter threshold reduces false positives |
| Reduced cooldown to 1.5s | More responsive alerting |
| Added warp overlay visualization | Provides visual feedback on how the perspective transform is behaving |

## 2nd Iteration Features

### Automatic Floor Quad Detection
- Uses Canny edge detection on the lower 60% of the frame
- Probabilistic Hough transform finds near-vertical lines (slope >= 1.0)
- Selects the leftmost and rightmost vertical lines as corridor boundaries
- Extends lines to frame edges to form a quadrilateral
- Falls back to a default trapezoid if detection fails
- No user interaction required

### Optical Flow Tracking
- Lucas-Kanade sparse optical flow tracks the 4 floor quad corners
- 21x21 pixel search window with 3 pyramid levels for robustness
- Updates the floor quad every frame for smooth tracking
- Automatically reinitializes if fewer than 4 points are successfully tracked

### Warp Overlay Visualization
- The reference frame (captured at initialization) is warped into the current camera view
- Blended at 35% opacity over the live feed
- Togglable with the O key
- Provides intuition about how the perspective mapping is performing

### Zero-Click Setup
- System starts detecting obstacles immediately upon launch
- No calibration steps, no file dependencies, no manual interaction needed
- User can optionally press R to force reinitialization

### Real-Time Object Detection
- Same YOLOv8 nano detection as 1st iteration
- Bounding boxes, labels, and confidence scores displayed
- Footpoint extraction for distance estimation

### Distance-Based Alert Zones
- **Danger zone (red footpoint):** Inside world rectangle AND within 1.0m ahead
- **Awareness zone (yellow footpoint):** Inside world rectangle but beyond 1.0m
- **Outside bounds:** Detected but not alerted

### Audio Warnings
- Same debounce (3 frames) and cooldown (1.5s) pattern
- Non-blocking threaded audio playback via `afplay`

### Bird's-Eye View Inset
- Top-down visualization of the world rectangle with obstacle positions
- 120 pixels per meter resolution

## Functional Requirements

| ID | Requirement | Status |
|---|---|---|
| FR-1 | System shall capture live video from iPhone via Continuity Camera | Implemented |
| FR-2 | System shall automatically detect the floor region without user input | Implemented |
| FR-3 | System shall track floor region corners using optical flow | Implemented |
| FR-4 | System shall auto-reinitialize when tracking is lost | Implemented |
| FR-5 | System shall compute homography from tracked corners to world coordinates each frame | Implemented |
| FR-6 | System shall detect objects in real-time using YOLOv8 | Implemented |
| FR-7 | System shall estimate real-world distance to detected objects | Implemented |
| FR-8 | System shall play audio alert when obstacle is within 1.0m in the corridor | Implemented |
| FR-9 | System shall debounce alerts (3 consecutive frames) | Implemented |
| FR-10 | System shall enforce 1.5s cooldown between alerts | Implemented |
| FR-11 | System shall display a toggleable warp overlay for visual feedback | Implemented |
| FR-12 | System shall display a bird's-eye view inset | Implemented |
| FR-13 | System shall allow manual reinitialization via R key | Implemented |

## Non-Functional Requirements

| ID | Requirement | Notes |
|---|---|---|
| NFR-1 | System should start detecting within seconds of launch | Auto-init replaces manual calibration |
| NFR-2 | Detection latency should support real-time use | YOLOv8 nano + LK optical flow are lightweight |
| NFR-3 | System should run on consumer hardware (MacBook) | CPU inference, no GPU required |
| NFR-4 | Audio alerts should be non-blocking | Threaded playback |
| NFR-5 | System should recover from tracking failure automatically | Auto-reinitialization implemented |

## Current Limitations
- **Edge detection depends on visible corridor lines:** If the floor has no visible edges (e.g., uniform carpet), the fallback trapezoid may not match the actual corridor
- **Flat ground assumption:** Homography assumes a planar floor surface
- **Optical flow drift:** Over time, tracked corners may drift from the true floor region; periodic reinitialization (R key) may be needed
- **COCO classes only:** YOLOv8 nano detects 80 object classes; unusual obstacles may be missed
- **macOS only:** Uses `afplay` for audio; not portable to other platforms
- **No directional guidance:** Alerts indicate presence of an obstacle but not which direction to avoid
- **Fixed 640x480 resolution:** May limit detection at longer distances
- **No persistent state:** Calibration is lost when the app restarts (by design, since it auto-recalibrates)

## Future Iterations
- Depth sensor integration for more accurate distance estimation
- Directional audio cues (left/right/stop)
- Mobile deployment for standalone use
- SLAM-based approaches for moving camera scenarios
- Improved floor detection using semantic segmentation
- Haptic feedback integration
- Multi-object prioritization (closest obstacle first)
