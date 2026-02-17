import cv2
import time
import os
import json
import threading
import numpy as np
from ultralytics import YOLO

# -------------------- Config --------------------
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.35

# Real-world calibration rectangle (meters)
CALIB_LEN_M = 3.0   # along the corridor (forward/back)
CALIB_WID_M = 1.5   # across the corridor (left/right)

# Alert thresholds (meters)
ALERT_DIST_M = 2.0        # obstacle <= this many meters ahead
LATERAL_MARGIN_M = CALIB_WID_M * 0.5  # half-width allowed from centerline

# Debounce & cooldown
FRAMES_NEEDED = 3
ALERT_COOLDOWN_S = 2.0

# Audio (macOS). Swap for Windows if needed.
WAV_ALERT_PATH = "warning.wav"

# Persist stuff
H_STORE = "homography.json"
CORRIDOR_STORE = "corridor_lines_img.json"  # user picks in image; we project to world

# ------------------------------------------------
model = YOLO(MODEL_PATH)

def speak_alert():
    threading.Thread(target=lambda: os.system(f'afplay "{WAV_ALERT_PATH}"')).start()

def footpoint(x1, y1, x2, y2):
    return (int((x1+x2)*0.5), int(y2))

def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)

def load_json(path):
    if not os.path.exists(path): return None
    with open(path, "r") as f:
        return json.load(f)

def perspective_warp_points(H, pts):
    """ pts: Nx2 float -> Nx2 float """
    if H is None or len(pts) == 0:
        return None
    P = np.array(pts, dtype=np.float32).reshape(-1,1,2)
    Q = cv2.perspectiveTransform(P, H)
    Q = Q.reshape(-1,2)
    return Q

def compute_homography_from_clicks(cap):
    """
    User clicks 4 floor points (clockwise) that form a real rectangle.
    We map them to (0,0),(LEN,0),(LEN,WID),(0,WID) in meters.
    """
    win = "Calibrate (C): Click 4 floor corners CW"
    cv2.namedWindow(win)
    clicks = []

    def on_mouse(e,x,y,flags,param):
        nonlocal clicks
        if e == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x,y))

    cv2.setMouseCallback(win, on_mouse)

    while True:
        ok, fr = cap.read()
        if not ok: break
        fr = cv2.resize(fr, (640,480))
        disp = fr.copy()
        cv2.putText(disp, "Click 4 floor corners CW | Backspace=undo | Enter=done",
                    (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        for p in clicks:
            cv2.circle(disp, p, 5, (0,255,255), -1)
        if len(clicks) >= 2:
            for i in range(len(clicks)-1):
                cv2.line(disp, clicks[i], clicks[i+1], (255,255,255), 2)
        if len(clicks) == 4:
            cv2.line(disp, clicks[3], clicks[0], (255,255,255), 2)

        cv2.imshow(win, disp)
        k = cv2.waitKey(10) & 0xFF
        if k == 13 and len(clicks) == 4:
            break
        elif k == 8 and clicks:
            clicks.pop()
        elif k == ord('q'):
            clicks = []
            break

    cv2.destroyWindow(win)
    if len(clicks) != 4:
        return None

    img_pts = np.array(clicks, dtype=np.float32)

    # World rectangle: define Y as "forward", X as "left/right"
    world_pts = np.array([
        [0.0,          0.0],
        [CALIB_LEN_M,  0.0],
        [CALIB_LEN_M,  CALIB_WID_M],
        [0.0,          CALIB_WID_M]
    ], dtype=np.float32)

    H, status = cv2.findHomography(img_pts, world_pts, method=0)
    if H is None:
        return None

    save_json(H_STORE, {"H": H.tolist()})
    return H

def load_H():
    d = load_json(H_STORE)
    if d is None: return None
    return np.array(d["H"], dtype=np.float64)

def select_corridor_lines_image(cap):
    """
    Pick left boundary (2 clicks) then right boundary (2 clicks) in IMAGE space.
    We’ll project this corridor polygon into WORLD space via H.
    """
    win = "Select Corridor Lines (S)"
    cv2.namedWindow(win)
    clicks = []

    def on_mouse(e,x,y,flags,param):
        nonlocal clicks
        if e == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x,y))

    cv2.setMouseCallback(win, on_mouse)

    while True:
        ok, fr = cap.read()
        if not ok: break
        fr = cv2.resize(fr, (640,480))
        disp = fr.copy()
        msg = "Left line: 2 clicks, Right line: 2 clicks | Backspace=undo | Enter=finish"
        cv2.putText(disp, msg, (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        for p in clicks:
            cv2.circle(disp, p, 5, (0,255,255), -1)
        if len(clicks) >= 2:
            cv2.line(disp, clicks[0], clicks[1], (255,255,255), 2)
        if len(clicks) >= 4:
            cv2.line(disp, clicks[2], clicks[3], (255,255,255), 2)

        cv2.imshow(win, disp)
        k = cv2.waitKey(10) & 0xFF
        if k == 13 and len(clicks) >= 4:
            break
        elif k == 8 and clicks:
            clicks.pop()
        elif k == ord('q'):
            clicks = []
            break

    cv2.destroyWindow(win)
    if len(clicks) < 4:
        return None
    data = {"left": [list(clicks[0]), list(clicks[1])],
            "right":[list(clicks[2]), list(clicks[3])]}
    save_json(CORRIDOR_STORE, data)
    return data

def build_corridor_poly_img(left_pts, right_pts, frame_shape):
    """Same as before: extend two lines to image top/bottom to form a quad polygon."""
    h, w = frame_shape[:2]
    def line(p1, p2):
        x1,y1=p1; x2,y2=p2
        return (y1-y2, x2-x1, x1*y2 - x2*y1)  # ax+by+c=0
    def inter(L1,L2):
        a1,b1,c1=L1; a2,b2,c2=L2
        d = a1*b2 - a2*b1
        if abs(d) < 1e-6: return None
        x = (b1*c2 - b2*c1)/d; y = (c1*a2 - c2*a1)/d
        return (int(round(x)), int(round(y)))
    def clamp(p):
        if p is None: return None
        x,y=p; return (max(0,min(w-1,x)), max(0,min(h-1,y)))

    L = line(tuple(left_pts[0]), tuple(left_pts[1]))
    R = line(tuple(right_pts[0]), tuple(right_pts[1]))
    top    = (0,1,0)
    bottom = (0,1,-h)

    TL = clamp(inter(L,top));    TR = clamp(inter(R,top))
    BL = clamp(inter(L,bottom)); BR = clamp(inter(R,bottom))
    pts = [p for p in (TL,TR,BR,BL) if p is not None]
    return np.array(pts, dtype=np.float32) if len(pts)==4 else None

def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: webcam not available")
        return

    # Wait for camera to warm up
    for _ in range(30):
        ok, _ = cap.read()
        if ok:
            break
        time.sleep(0.1)

    # Load any saved homography and corridor lines
    H = load_H()
    corridor_img = load_json(CORRIDOR_STORE)

    last_alert_ts = 0.0
    hit_streak = 0

    # Cached world polygon for speed
    corridor_world_poly = None

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.resize(frame, (640,480))
        h,w = frame.shape[:2]

        # Rebuild world polygon if we have H & corridor lines
        if H is not None and corridor_img is not None:
            left_pts  = corridor_img["left"]
            right_pts = corridor_img["right"]
            img_poly = build_corridor_poly_img(left_pts, right_pts, frame.shape)
            if img_poly is not None:
                corridor_world_poly = perspective_warp_points(H, img_poly)
        else:
            corridor_world_poly = None

        # Draw image-space corridor outline for user feedback
        if corridor_img is not None:
            left_pts, right_pts = corridor_img["left"], corridor_img["right"]
            img_poly_vis = build_corridor_poly_img(left_pts, right_pts, frame.shape)
            if img_poly_vis is not None:
                cv2.polylines(frame, [img_poly_vis.reshape((-1,1,2)).astype(int)], True, (255,255,255), 2)

        # YOLO
        try:
            res = model(frame, verbose=False)[0]
        except Exception as e:
            print("Prediction error:", e)
            cv2.imshow("Path-Aware (Homography)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            continue

        intruder_now = False
        world_points_for_inset = []  # for visualization

        # Helper: point-in-polygon (world)
        def point_in_world_poly(pt_world, poly_world):
            if poly_world is None or len(poly_world) < 3: return False
            # cv2 pointPolygonTest expects int contour; ok to cast
            cont = poly_world.astype(np.float32).reshape((-1,1,2))
            return cv2.pointPolygonTest(cont, (float(pt_world[0]), float(pt_world[1])), False) >= 0

        for b in res.boxes:
            conf = float(b.conf[0])
            if conf < CONFIDENCE_THRESHOLD: 
                continue
            x1,y1,x2,y2 = map(int, b.xyxy[0])
            cls_id = int(b.cls[0])
            label = model.names.get(cls_id, str(cls_id))

            fp_img = footpoint(x1,y1,x2,y2)
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.circle(frame, fp_img, 5, (200,200,200), -1)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(18,y1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

            if H is None or corridor_world_poly is None:
                continue

            # Project footpoint to world (meters)
            fp_world = perspective_warp_points(H, [fp_img])[0]  # (X=forward, Y=left/right) by our definition
            X, Y = float(fp_world[0]), float(fp_world[1])
            world_points_for_inset.append((X,Y))

            inside = point_in_world_poly(fp_world, corridor_world_poly)

            # Distance rules in meters:
            # ahead if 0 < X < ALERT_DIST_M (we defined world Y as lateral, X as forward)
            ahead = (0.0 < X <= ALERT_DIST_M)
            lateral_ok = (abs(Y - (CALIB_WID_M*0.5)) <= LATERAL_MARGIN_M)  # centerline at mid-width

            if inside and ahead and lateral_ok:
                intruder_now = True
                cv2.circle(frame, fp_img, 8, (0,0,255), -1)  # red in image HUD
            elif inside:
                cv2.circle(frame, fp_img, 8, (0,255,255), -1)

        # Debounce + cooldown
        now = time.time()
        if intruder_now:
            hit_streak += 1
        else:
            hit_streak = 0

        alerted = False
        if hit_streak >= FRAMES_NEEDED and (now - last_alert_ts) >= ALERT_COOLDOWN_S:
            last_alert_ts = now
            hit_streak = 0
            alerted = True
            speak_alert()

        # HUD banner
        if intruder_now or alerted:
            cv2.rectangle(frame, (0,0), (w,40), (0,0,255), -1)
            cv2.putText(frame, "OBSTACLE IN PATH — CLOSE (meters)", (10,28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        # ---- Bird’s-eye inset (world) for intuition ----
        if corridor_world_poly is not None:
            # Build a small canvas where X (forward) down, Y (left/right) across
            scale = 120  # pixels per meter for inset
            pad = 10
            Wm = CALIB_WID_M
            Lm = CALIB_LEN_M
            inset = np.zeros((int(Lm*scale)+2*pad, int(Wm*scale)+2*pad, 3), np.uint8)

            # Draw corridor polygon (world)
            poly_px = []
            for X,Y in corridor_world_poly:
                u = int(pad + (Y)*scale)
                v = int(pad + (X)*scale)
                poly_px.append([u,v])
            poly_px = np.array(poly_px, dtype=np.int32).reshape((-1,1,2))
            cv2.polylines(inset, [poly_px], True, (255,255,255), 2)

            # Draw obstacles (world)
            for X,Y in world_points_for_inset:
                u = int(pad + (Y)*scale)
                v = int(pad + (X)*scale)
                cv2.circle(inset, (u,v), 4, (0,0,255), -1)

            # Put inset on main frame
            Hs, Ws = inset.shape[:2]
            x0, y0 = w - Ws - 8, 8
            frame[y0:y0+Hs, x0:x0+Ws] = cv2.resize(inset, (Ws, Hs))

        cv2.putText(frame, "[C] calibrate homography  [S] select corridor  [Q] quit",
                    (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

        cv2.imshow("Path-Aware (Homography)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('c'):
            H = compute_homography_from_clicks(cap)
        elif k == ord('s'):
            corridor_img = select_corridor_lines_image(cap)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()
