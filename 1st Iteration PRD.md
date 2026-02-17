# 1st Iteration PRD — Vision-Based Obstacle Detection

## Problem Statement
Visually impaired individuals face significant challenges navigating indoor environments such as corridors, hallways, and walkways. Existing solutions (white canes, guide dogs) have limitations in detecting obstacles at a distance or providing advance warning. A real-time, vision-based system that can detect obstacles and warn users before a collision would meaningfully improve safety and independence.

## Solution Overview
A computer vision application that uses a smartphone camera as input, detects obstacles using deep learning (YOLOv8), estimates real-world distances using homography-based perspective transformation, and delivers audio alerts when obstacles enter the user's walking path within a dangerous distance.

## Hardware Setup
- **Camera:** iPhone (used as a wireless webcam via macOS Continuity Camera)
- **Processing:** MacBook (runs all computer vision and detection logic)
- **Connection:** iPhone streams video to MacBook wirelessly over the local network using Apple's Continuity Camera feature — the iPhone appears as a standard webcam (device index 0) to OpenCV
- **Audio Output:** MacBook speakers or connected headphones for alert playback

## 1st Iteration Scope

### Features

#### Real-Time Object Detection
- YOLOv8 nano model processes each camera frame
- Detects common objects (people, bags, furniture, etc.) from the COCO dataset
- Minimum confidence threshold of 0.35 to filter weak detections
- Bounding boxes and labels displayed on the live video feed

#### Homography-Based Distance Estimation
- User performs a one-time calibration by clicking 4 floor points that form a known real-world rectangle (default: 3.0m x 1.5m)
- A homography matrix maps image pixels to real-world meter coordinates
- Enables accurate distance measurement from the camera to detected objects
- Calibration is saved to `homography.json` and persists between sessions

#### User-Defined Corridor Boundaries
- User selects left and right boundary lines in the camera view to define the walking path
- Boundaries are extended to frame edges and projected to world coordinates
- Only obstacles within the defined corridor trigger alerts
- Corridor configuration is saved to `corridor_lines_img.json` and persists between sessions

#### Distance-Based Alert Zones
- Objects within the corridor are classified by distance:
  - **Danger zone (red):** Within 2.0m ahead and within lateral margin — triggers alert
  - **Awareness zone (yellow):** Inside corridor but outside danger threshold — visual indicator only
  - **Outside corridor:** Detected but ignored for alerting purposes

#### Audio Warnings
- Audio alert (`warning.wav`) played via macOS `afplay` when an obstacle enters the danger zone
- Debounce: Requires 3 consecutive frames of detection before triggering (reduces false positives)
- Cooldown: Minimum 2-second gap between consecutive alerts (prevents alert fatigue)
- Non-blocking: Audio plays in a separate thread to avoid freezing the video feed

#### Bird's-Eye View Visualization
- A small inset in the corner of the video feed shows a top-down (bird's-eye) view of the corridor
- Obstacle positions are plotted in world coordinates (meters)
- Provides spatial intuition about where obstacles are relative to the user

#### Persistent Calibration
- Homography matrix and corridor lines are saved as JSON files
- On subsequent runs, calibration is loaded automatically — no need to recalibrate each time

## Functional Requirements

| ID | Requirement | Status |
|---|---|---|
| FR-1 | System shall capture live video from the iPhone via Continuity Camera | Implemented |
| FR-2 | System shall detect objects in real-time using YOLOv8 | Implemented |
| FR-3 | System shall allow user to calibrate a homography via 4 floor points | Implemented |
| FR-4 | System shall allow user to define corridor boundaries via 4 clicks | Implemented |
| FR-5 | System shall estimate real-world distance to detected objects | Implemented |
| FR-6 | System shall play an audio alert when an obstacle is within 2m in the corridor | Implemented |
| FR-7 | System shall debounce alerts (3 consecutive frames) | Implemented |
| FR-8 | System shall enforce a 2-second cooldown between alerts | Implemented |
| FR-9 | System shall persist calibration data between sessions | Implemented |
| FR-10 | System shall display a bird's-eye view inset of the corridor | Implemented |

## Non-Functional Requirements

| ID | Requirement | Notes |
|---|---|---|
| NFR-1 | Detection latency should be low enough for real-time use | YOLOv8 nano chosen for speed |
| NFR-2 | System should run on consumer hardware (MacBook) | No GPU required; CPU inference |
| NFR-3 | Audio alerts should be non-blocking | Threaded playback implemented |
| NFR-4 | Calibration should be intuitive for a non-technical user | Interactive click-based UI |

## Current Limitations
- **Single camera angle:** Homography assumes a fixed, static camera position; moving the camera invalidates calibration
- **Flat ground assumption:** Homography works on a flat floor plane; stairs or ramps will produce inaccurate distances
- **COCO classes only:** YOLOv8 nano detects 80 COCO object classes; unusual obstacles (e.g., low-hanging branches, glass doors) may not be detected
- **macOS only:** Audio playback uses `afplay`; corridor display uses OpenCV GUI — not portable to mobile
- **No directional guidance:** Alerts indicate an obstacle exists but do not suggest which direction to avoid it
- **Manual calibration required:** User must manually click calibration points on first run
- **Frame resolution fixed at 640x480:** May limit detection accuracy at longer distances

## Future Iterations
- Mobile deployment (iOS/Android) for standalone use
- Directional audio cues (left/right/stop)
- Automatic corridor detection without manual boundary selection
- Support for dynamic/moving camera (SLAM-based approaches)
- Integration with haptic feedback devices
- Improved obstacle classification and prioritization
- Multi-camera or depth sensor support
