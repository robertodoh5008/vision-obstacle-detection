import cv2
import numpy as np
import time, os, threading
from ultralytics import YOLO

# -------------------- Config --------------------
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.35

# World rectangle (meters). This defines the *scale* of your floor patch.
CALIB_LEN_M = 3.0   # forward (X)
CALIB_WID_M = 1.5   # left-right (Y)

# Alert logic (meters)
ALERT_DIST_M = 2.0          # alert if obstacle X (forward) <= this
FRAMES_NEEDED = 3           # debounce
ALERT_COOLDOWN_S = 1.5

# Simple flat-object filter:
# proxy_height = box_height_pixels * forward_distance_m
# If proxy_height < threshold -> treat as FLAT, not obstacle.
FLAT_HEIGHT_SCORE_THRESH = 180.0   # you can tune after testing

# UI
OVERLAY_ALPHA = 0.35        # blend strength for warped overlay
INSET_SCALE_PX_PER_M = 120  # bird's-eye inset resolution
WAV_ALERT_PATH = "warning.wav"

# ------------------------------------------------
model = YOLO(MODEL_PATH)


def speak_alert():
    threading.Thread(target=lambda: os.system(f'afplay "{WAV_ALERT_PATH}"')).start()


# ---------- small helpers ----------
def draw_quad(img, quad, color, thick=2):
    q = quad.reshape(-1, 2).astype(int)
    cv2.polylines(img, [q.reshape((-1, 1, 2))], True, color, thick)
    for i, (x, y) in enumerate(q):
        cv2.circle(img, (x, y), 4, color, -1)
        cv2.putText(img, str(i + 1), (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def order_bl_br_tr_tl(pts):
    p = np.array(pts, dtype=np.float32)
    idx = np.argsort(p[:, 1])
    top2 = p[idx[:2]]
    bot2 = p[idx[2:]]
    top2 = top2[np.argsort(top2[:, 0])]
    bot2 = bot2[np.argsort(bot2[:, 0])]
    BL, BR = bot2[0], bot2[1]
    TL, TR = top2[0], top2[1]
    return np.array([BL, BR, TR, TL], dtype=np.float32)


def auto_floor_quad(frame):
    """Find two near-vertical lines at the bottom and form a quad. Fallback = trapezoid."""
    h, w = frame.shape[:2]
    roi_y0 = int(h * 0.40)
    gray = cv2.cvtColor(frame[roi_y0:], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0),
                      60, 160, apertureSize=3, L2gradient=True)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60,
                            minLineLength=int(0.15 * w), maxLineGap=10)

    if lines is not None and len(lines) > 1:
        cands = []
        for x1, y1, x2, y2 in lines[:, 0, :]:
            y1 += roi_y0
            y2 += roi_y0
            dx = x2 - x1
            dy = y2 - y1
            slope = 1e9 if dx == 0 else dy / float(dx)
            if abs(slope) >= 1.0:  # keep vertical-ish
                cands.append(((x1, y1), (x2, y2)))
        if len(cands) >= 2:
            xs = [(((p1[0] + p2[0]) * 0.5), (p1, p2)) for (p1, p2) in cands]
            xs.sort(key=lambda t: t[0])
            (p1L, p2L) = xs[0][1]
            (p1R, p2R) = xs[-1][1]

            def abcline(p1, p2):
                x1, y1 = p1
                x2, y2 = p2
                return (y1 - y2, x2 - x1, x1 * y2 - x2 * y1)

            def inter(L1, L2):
                a1, b1, c1 = L1
                a2, b2, c2 = L2
                d = a1 * b2 - a2 * b1
                if abs(d) < 1e-9:
                    return None
                x = (b1 * c2 - b2 * c1) / d
                y = (c1 * a2 - c2 * a1) / d
                return (x, y)

            L, R = abcline(p1L, p2L), abcline(p1R, p2R)
            top = (0, 1, 0)
            bottom = (0, 1, -h)
            TL, TR, BL, BR = inter(L, top), inter(R, top), inter(L, bottom), inter(R, bottom)
            if None not in (TL, TR, BL, BR):
                clamp = lambda p: (np.clip(p[0], 0, w - 1),
                                   np.clip(p[1], 0, h - 1))
                TL, TR, BL, BR = map(clamp, (TL, TR, BL, BR))
                return order_bl_br_tr_tl([BL, BR, TR, TL])

    # Fallback trapezoid
    BL = (int(0.18 * w), int(0.96 * h))
    BR = (int(0.82 * w), int(0.96 * h))
    TR = (int(0.70 * w), int(0.50 * h))
    TL = (int(0.30 * w), int(0.50 * h))
    return order_bl_br_tr_tl([BL, BR, TR, TL])


def footpoint_xyxy(x1, y1, x2, y2):
    return (int((x1 + x2) * 0.5), int(y2))


# ---------- main ----------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not available")
        return

    ok, prev = cap.read()
    if not ok:
        print("No frame")
        return
    prev = cv2.resize(prev, (640, 480))

    # Auto-init floor quad and LK tracking anchor (t0)
    quad_now = auto_floor_quad(prev)
    t0_frame = prev.copy()
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    p_prev = quad_now.reshape(-1, 1, 2).astype(np.float32)

    # Constant world rectangle (meters)
    world_rect = np.array([
        [0.0,          0.0],
        [CALIB_LEN_M,  0.0],
        [CALIB_LEN_M,  CALIB_WID_M],
        [0.0,          CALIB_WID_M]
    ], dtype=np.float32)  # order BL,BR,TR,TL in X(→),Y(↔)

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )

    H_img2world = None
    frame_count = 0
    overlay_on = True
    last_alert_ts = 0.0
    hit_streak = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Track floor corners
        p_next, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray,
                                                   p_prev, None, **lk_params)
        if p_next is None or st is None or int(st.sum()) < 4:
            # Reinitialize if lost
            quad_now = auto_floor_quad(frame)
            t0_frame = frame.copy()
            p_prev = quad_now.reshape(-1, 1, 2).astype(np.float32)
            prev_gray = gray.copy()
            frame_count = 0
            H_img2world = None
            continue

        p_prev = p_next
        prev_gray = gray
        frame_count += 1
        quad_now = p_next.reshape(-1, 2)

        # Compute image->world homography from current corners to metric rectangle
        H, mask = cv2.findHomography(
            quad_now.astype(np.float32),
            world_rect,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0
        )
        if H is not None and np.all(np.isfinite(H)):
            H_img2world = H

        # ---------- Visualization base ----------
        view = frame.copy()
        draw_quad(view, quad_now, (0, 255, 0), 2)
        cv2.putText(view, f"t0+{frame_count}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Optional overlay of warped t0 for intuition
        if H_img2world is not None and overlay_on:
            try:
                H_world2img = np.linalg.inv(H_img2world)
            except np.linalg.LinAlgError:
                H_world2img = None

            if H_world2img is not None:
                warped_t0 = cv2.warpPerspective(
                    t0_frame, H_world2img,
                    (view.shape[1], view.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(20, 20, 20)
                )
                view = cv2.addWeighted(view, 1.0, warped_t0,
                                       OVERLAY_ALPHA, 0)
                wrld_rect_img = cv2.perspectiveTransform(
                    world_rect.reshape(-1, 1, 2),
                    H_world2img
                ).reshape(-1, 2)
                draw_quad(view, wrld_rect_img, (0, 128, 255), 2)

        # ---------- YOLO + path-aware + flat-object filter ----------
        intruder_now = False
        world_points_for_inset = []

        if H_img2world is not None:
            try:
                res = model(view, verbose=False)[0]
            except Exception:
                res = None

            if res is not None:
                for b in res.boxes:
                    conf = float(b.conf[0])
                    if conf < CONFIDENCE_THRESHOLD:
                        continue

                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    cls_id = int(b.cls[0])
                    label = model.names.get(cls_id, str(cls_id))

                    box_h = max(1, y2 - y1)  # avoid zero
                    fp = footpoint_xyxy(x1, y1, x2, y2)

                    # Draw base box & footpoint
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(view, fp, 5, (210, 210, 210), -1)

                    # image -> world (meters) for the footpoint
                    P = np.array([[fp]], dtype=np.float32)  # 1x1x2
                    W = cv2.perspectiveTransform(P, H_img2world).reshape(-1, 2)[0]
                    X, Y = float(W[0]), float(W[1])   # forward, left-right
                    world_points_for_inset.append((X, Y))

                    inside = (0.0 <= X <= CALIB_LEN_M) and (0.0 <= Y <= CALIB_WID_M)
                    ahead = (0.0 < X <= ALERT_DIST_M)

                    # Build label text and apply flat filter if needed
                    label_text = f"{label} {conf:.2f}"

                    if inside and ahead:
                        # Flatness proxy: box height * forward distance
                        height_score = box_h * max(X, 0.01)

                        if height_score < FLAT_HEIGHT_SCORE_THRESH:
                            # Treat as flat-on-floor candidate: NO obstacle
                            label_text += " [FLAT]"
                            cv2.circle(view, fp, 8, (255, 255, 0), -1)  # cyan
                        else:
                            # Real obstacle
                            intruder_now = True
                            label_text += " [OBST]"
                            cv2.circle(view, fp, 8, (0, 0, 255), -1)   # red
                    elif inside:
                        # In path corridor but far away
                        cv2.circle(view, fp, 8, (0, 255, 255), -1)   # yellow

                    # Draw final label text
                    cv2.putText(view, label_text, (x1, max(18, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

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

        if intruder_now or alerted:
            h, w = view.shape[:2]
            cv2.rectangle(view, (0, 0), (w, 40), (0, 0, 255), -1)
            cv2.putText(view, "OBSTACLE IN PATH — CLOSE", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # ---- Bird’s-eye inset (world) ----
        if H_img2world is not None:
            scale = INSET_SCALE_PX_PER_M
            pad = 10
            Lm, Wm = CALIB_LEN_M, CALIB_WID_M
            inset = np.zeros((int(Lm * scale) + 2 * pad,
                              int(Wm * scale) + 2 * pad, 3), np.uint8)

            # Draw corridor rectangle
            rect_pts = np.array([[0, 0], [Lm, 0], [Lm, Wm], [0, Wm]],
                                dtype=np.float32)
            poly_px = []
            for Xw, Yw in rect_pts:
                u = int(pad + Yw * scale)   # horizontal = Y
                v = int(pad + Xw * scale)   # vertical   = X
                poly_px.append([u, v])
            poly_px = np.array(poly_px, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(inset, [poly_px], True, (255, 255, 255), 2)

            # Obstacles + flats (just for visualization)
            for Xw, Yw in world_points_for_inset:
                u = int(pad + Yw * scale)
                v = int(pad + Xw * scale)
                cv2.circle(inset, (u, v), 4, (0, 0, 255), -1)

            Hs, Ws = inset.shape[:2]
            x0, y0 = view.shape[1] - Ws - 8, 8
            view[y0:y0 + Hs, x0:x0 + Ws] = cv2.resize(inset, (Ws, Hs))

        cv2.putText(view, "[r] reinit  [o] overlay  [q] quit",
                    (10, view.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        cv2.imshow("Path-aware YOLO (no-click homography + flat filter)", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('o'):
            overlay_on = not overlay_on
        if k == ord('r'):
            quad_now = auto_floor_quad(frame)
            t0_frame = frame.copy()
            p_prev = quad_now.reshape(-1, 1, 2).astype(np.float32)
            prev_gray = gray.copy()
            frame_count = 0
            H_img2world = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
