import cv2
import numpy as np
import time, os, threading
from ultralytics import YOLO

# -------------------- Config --------------------
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.35

# Video source for evaluation
VIDEO_SOURCE = 0   # <--- change to your video

# World rectangle (meters). This defines the *scale* of your floor patch.
CALIB_LEN_M = 3.0   # forward (X)
CALIB_WID_M = 1.5   # left-right (Y)

# Alert logic (meters)
ALERT_DIST_M = 2.0          # alert if obstacle X (forward) <= this
FRAMES_NEEDED = 3           # debounce
ALERT_COOLDOWN_S = 1.5

# Planarity-based flat-object filter
PLANARITY_FLAT_THRESH_PX = 2.5   # mean reprojection error < 2.5 px -> FLAT
MIN_PLANAR_FEATURES = 15         # need at least this many good features

# UI
OVERLAY_ALPHA = 0.35             # blend strength for warped overlay
INSET_SCALE_PX_PER_M = 120       # bird’s-eye inset resolution
WAV_ALERT_PATH = "warning.wav"

# ------------------------------------------------
model = YOLO(MODEL_PATH)
orb = cv2.ORB_create(nfeatures=100)   # for object features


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


def bbox_iou(a, b):
    """IoU between two boxes a=(x1,y1,x2,y2), b=(x1,y1,x2,y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / float(area_a + area_b - inter + 1e-9)


# ---------- main ----------
def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("Could not open video source:", VIDEO_SOURCE)
        return

    ok, prev = cap.read()
    if not ok:
        print("No frame from video")
        return
    prev = cv2.resize(prev, (640, 480))

    # Auto-init floor quad and LK tracking anchor (t0)
    quad_now = auto_floor_quad(prev)
    t0_frame = prev.copy()
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    p_prev = quad_now.reshape(-1, 1, 2).astype(np.float32)

    # Constant world rectangle (meters)
    world_rect = np.array([
        [0.0, 0.0],
        [CALIB_LEN_M, 0.0],
        [CALIB_LEN_M, CALIB_WID_M],
        [0.0, CALIB_WID_M]
    ], dtype=np.float32)  # order BL,BR,TR,TL in X(→),Y(↔)

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )

    H_img2world = None
    H_prev_img2world = None  # for floor-plane motion
    frame_count = 0
    overlay_on = True
    last_alert_ts = 0.0
    hit_streak = 0

    # For planarity across frames
    prev_dets = []   # list of dicts: {bbox, pts, inside, ahead, is_flat}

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
            H_prev_img2world = None
            prev_dets = []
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
        H_world2img = None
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

        # ---------- 1) Planarity classification for previous detections ----------
        # We compare prev_dets (frame t-1) to current frame using floor-plane homography
        det_planarity_for_curr = {}  # index in current det list -> is_flat (True/False/None)

        H_floor_prev_to_curr = None
        if H_prev_img2world is not None and H_img2world is not None:
            try:
                H_world2img_curr = np.linalg.inv(H_img2world)
                H_floor_prev_to_curr = H_world2img_curr @ H_prev_img2world
            except np.linalg.LinAlgError:
                H_floor_prev_to_curr = None

        # We will fill det_planarity_for_curr AFTER we know current boxes
        # by IoU-matching prev_dets (which will get is_flat here) to new boxes.

        # First, compute is_flat for each prev_det if we have a floor homography
        if H_floor_prev_to_curr is not None and len(prev_dets) > 0:
            for det in prev_dets:
                pts_prev = det["pts"]
                if pts_prev is None or len(pts_prev) < MIN_PLANAR_FEATURES:
                    det["is_flat"] = None
                    continue

                # Track those points with LK prev_gray->gray
                pts_prev_reshaped = pts_prev.reshape(-1, 1, 2)
                pts_next, st_obj, _ = cv2.calcOpticalFlowPyrLK(
                    det["prev_gray"], gray, pts_prev_reshaped, None,
                    winSize=(15, 15), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01)
                )
                if pts_next is None:
                    det["is_flat"] = None
                    continue

                pts_prev_good = pts_prev_reshaped[st_obj.flatten() == 1].reshape(-1, 2)
                pts_next_good = pts_next[st_obj.flatten() == 1].reshape(-1, 2)
                if len(pts_prev_good) < MIN_PLANAR_FEATURES:
                    det["is_flat"] = None
                    continue

                # Predict where those points WOULD go if glued to floor plane
                ones = np.ones((pts_prev_good.shape[0], 1), dtype=np.float32)
                pts_h = np.hstack([pts_prev_good, ones])  # N x 3
                proj = pts_h @ H_floor_prev_to_curr.T      # N x 3
                proj_xy = proj[:, :2] / proj[:, 2:3]

                errs = np.linalg.norm(pts_next_good - proj_xy, axis=1)
                mean_err = float(np.mean(errs))

                # Save classification: True=flat, False=raised
                if mean_err < PLANARITY_FLAT_THRESH_PX:
                    det["is_flat"] = True
                else:
                    det["is_flat"] = False

        # ---------- 2) YOLO detections on current frame ----------
        intruder_now = False
        world_points_for_inset = []
        curr_boxes = []          # list of (x1,y1,x2,y2)
        curr_inside_ahead = []   # parallel list of booleans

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

                    box = (x1, y1, x2, y2)
                    curr_boxes.append(box)

                    # footpoint in image
                    fp = footpoint_xyxy(x1, y1, x2, y2)

                    # image -> world (meters) for footpoint
                    P = np.array([[fp]], dtype=np.float32)
                    W = cv2.perspectiveTransform(P, H_img2world).reshape(-1, 2)[0]
                    X, Y = float(W[0]), float(W[1])   # forward, left-right
                    world_points_for_inset.append((X, Y))

                    inside = (0.0 <= X <= CALIB_LEN_M) and (0.0 <= Y <= CALIB_WID_M)
                    ahead = (0.0 < X <= ALERT_DIST_M)
                    curr_inside_ahead.append((inside, ahead))

                    # we'll decide flat vs obstacle after we IoU-match with prev_dets
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(view, fp, 5, (210, 210, 210), -1)
                    cv2.putText(view, f"{label} {conf:.2f}", (x1, max(18, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        # ---------- 3) Match prev_dets to curr_boxes and apply planarity ----------
        # det_planarity_for_curr: idx -> True (flat), False (obst), None (unknown)
        det_planarity_for_curr = {i: None for i in range(len(curr_boxes))}

        if len(prev_dets) > 0 and len(curr_boxes) > 0:
            for i_curr, box_curr in enumerate(curr_boxes):
                best_iou = 0.0
                best_flat = None
                for det in prev_dets:
                    box_prev = det["bbox"]
                    iou = bbox_iou(box_curr, box_prev)
                    if iou > best_iou:
                        best_iou = iou
                        best_flat = det.get("is_flat", None)
                if best_iou >= 0.3:   # only trust reasonably overlapping boxes
                    det_planarity_for_curr[i_curr] = best_flat

        # Now use planarity labels to decide intruder / FLAT / OBST
        for i_box, box in enumerate(curr_boxes):
            (x1, y1, x2, y2) = box
            fp_world = world_points_for_inset[i_box]
            inside, ahead = curr_inside_ahead[i_box]
            is_flat = det_planarity_for_curr[i_box]

            fp_img = footpoint_xyxy(x1, y1, x2, y2)

            label_circle_color = (0, 255, 255)  # default: far in-path = yellow
            label_suffix = ""

            if inside and ahead:
                if is_flat is True:
                    # classified as flat-on-floor: NO obstacle
                    label_circle_color = (255, 255, 0)  # cyan
                    label_suffix = " [FLAT]"
                else:
                    # either is_flat is False or None -> treat as real obstacle
                    intruder_now = True
                    label_circle_color = (0, 0, 255)   # red
                    label_suffix = " [OBST]"
            elif inside:
                label_circle_color = (0, 255, 255)     # in corridor but far

            cv2.circle(view, fp_img, 8, label_circle_color, -1)

            # append suffix to the already-drawn label
            # (for simplicity we don't redraw full text; optional)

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

            # Obstacles / candidates (we draw all world points as red dots)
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

        cv2.imshow("Path-aware YOLO (planarity flat filter)", view)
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
            H_prev_img2world = None
            prev_dets = []

        # ------- update state for next iteration -------
        H_prev_img2world = H_img2world

        # Store detections + ORB points for planarity in the NEXT frame
        new_prev_dets = []
        if len(curr_boxes) > 0:
            for i_box, box in enumerate(curr_boxes):
                (x1, y1, x2, y2) = box
                inside, ahead = curr_inside_ahead[i_box]

                # extract ORB keypoints inside bbox
                roi = gray[max(0, y1):min(gray.shape[0], y2),
                           max(0, x1):min(gray.shape[1], x2)]
                if roi.size == 0:
                    pts = None
                else:
                    kps = orb.detect(roi, None)
                    if not kps:
                        pts = None
                    else:
                        kps, _ = orb.compute(roi, kps)
                        pts = np.array(
                            [[kp.pt[0] + x1, kp.pt[1] + y1] for kp in kps],
                            dtype=np.float32
                        )

                new_prev_dets.append({
                    "bbox": box,
                    "pts": pts,
                    "inside": inside,
                    "ahead": ahead,
                    "is_flat": None,
                    "prev_gray": gray.copy()
                })

        prev_dets = new_prev_dets

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
