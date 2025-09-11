import cv2, time, numpy as np
from threading import Lock
from ultralytics import YOLO
import supervision as sv

from fight_detector import FightDetector, FightConfig

# ---------- Shared state used by Flask ----------
LATEST = {
    "count": 0,
    "density_value": 0.0,
    "density_level": "LOW",
    "capacity_ratio": 0.0,
    "abnormal": False,
    "abnormal_label": "normal",
    "abnormal_conf": 0.0,
    "last_alert_ts": None
}
SLOCK = Lock()

# ---------- Config ----------
MODEL_PATH = "./yolov8n.pt"
ZONE_POLY_NORM = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=float)
PIXELS_PER_METER = 100.0
CAPACITY = 60
BANDS = (0.50, 0.85)
EMA_ALPHA = 0.2
YOLO_SKIP = 30   # run YOLO every N frames


def density_band(ratio: float) -> str:
    low, med = BANDS
    if ratio > med: return "HIGH"
    if ratio > low: return "MEDIUM"
    return "LOW"


def update_latest(**kwargs):
    with SLOCK:
        for k,v in kwargs.items():
            LATEST[k] = v


def main(output=False, cam=0, desired_w=1280, desired_h=720, fps_limit=0):
    # cam can be int (webcam) or str (video path)
    if isinstance(cam, int):
        cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(cam)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, desired_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, desired_h)

    model = YOLO(MODEL_PATH)
    box_annot = sv.BoxAnnotator(thickness=2, text_thickness=2, text_scale=1)
    fight = FightDetector(FightConfig())

    zone = None
    zone_px = None
    prev_t = 0.0
    ema_count = None

    frame_idx = 0
    last_det = sv.Detections.empty()

    try:
        while True:
            if fps_limit > 0:
                now = time.time()
                sleep_for = (1.0 / fps_limit) - (now - prev_t)
                if sleep_for > 0:
                    time.sleep(sleep_for)
                prev_t = time.time()

            ok, frame = cap.read()
            if not ok:
                # loop video files
                if not isinstance(cam, int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            h, w = frame.shape[:2]
            frame_idx += 1

            # scale zone to actual frame size
            zone_px = (ZONE_POLY_NORM * np.array([w, h])).astype(int)
            if zone is None or zone.frame_resolution_wh != (w, h):
                zone = sv.PolygonZone(polygon=zone_px, frame_resolution_wh=(w, h))

            # --- YOLO inference every N frames ---
            if frame_idx % YOLO_SKIP == 0:
                result = model(frame, imgsz=640, agnostic_nms=True, verbose=False)[0]
                det = sv.Detections.from_ultralytics(result)
                if det.class_id.size > 0:
                    det = det[det.class_id == 0]  # people only
                last_det = det
            else:
                det = last_det  # reuse previous detections

            # labels (optional)
            labels = []
            if det.class_id.size > 0:
                for conf, cid in zip(det.confidence, det.class_id):
                    name = model.names.get(int(cid), str(cid))
                    labels.append(f"{name} {conf:.2f}")

            frame = box_annot.annotate(scene=frame, detections=det, labels=labels)
            zone.trigger(detections=det)

            # ---- people count (EMA smoothing) ----
            raw_count = len(det)
            ema_count = raw_count if ema_count is None else (EMA_ALPHA*raw_count + (1-EMA_ALPHA)*ema_count)
            count = int(round(ema_count))

            # ---- density (people/m^2) ----
            area_px = cv2.contourArea(zone_px)
            area_m2 = area_px / (PIXELS_PER_METER**2) if PIXELS_PER_METER > 0 else 0.0
            density_val = (count / area_m2) if area_m2 > 0 else 0.0

            # ---- capacity band ----
            ratio = count / max(1, CAPACITY)
            level = density_band(ratio)

            # ---- abnormal behavior (heuristic) ----
            ab_label, ab_conf = fight.process(frame)
            abnormal = (ab_label == "fight") and (ab_conf >= 0.6)

            # update shared state
            update_latest(
                count=count,
                density_value=float(density_val),
                density_level=level,
                capacity_ratio=float(ratio),
                abnormal=abnormal,
                abnormal_label=ab_label,
                abnormal_conf=float(ab_conf),
                last_alert_ts=time.time() if abnormal else LATEST.get("last_alert_ts")
            )

            # HUD overlay
            cv2.putText(frame, f"People: {count}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
            cv2.putText(frame, f"Density: {density_val:.2f} people/m^2", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,0), 3)
            cv2.putText(frame, f"Level: {level} ({ratio:.2f} of {CAPACITY})", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 3)
            if abnormal:
                cv2.putText(frame, f"ALERT: {ab_label.upper()} ({ab_conf:.2f})", (30, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)

            if not output:
                cv2.imshow("Crowd Monitor", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            else:
                ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' +
                           jpeg.tobytes() +
                           b'\r\n')
    finally:
        cap.release()
        cv2.destroyAllWindows()
