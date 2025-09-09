import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# Normalized polygon covering the whole frame
ZONE_POLYGON = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])

# Assumption: 1 meter = 100 pixels (adjust as needed)
PIXELS_PER_METER = 100

# Density threshold (people per m²) — tune this
DENSITY_THRESHOLD = 2.0  # Example: above 2 people/m² = high crowd density


def main(output=False):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    model = YOLO("yolov8l.pt")
    box_annotator = sv.BoxAnnotator(thickness=2, text_thickness=2, text_scale=1)

    # Scale polygon to frame size (still needed for density calculation)
    zone_polygon = (ZONE_POLYGON * np.array([1280, 720])).astype(int)
    zone = sv.PolygonZone(polygon=zone_polygon, frame_resolution_wh=(1280, 720))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model(frame, agnostic_nms=True)[0]
        detections = sv.Detections.from_yolov8(result)
        detections = detections[detections.class_id == 0]  # Only people

        labels = [
            f"{model.model.names[class_id]} {confidence:0.2f}"
            for _, confidence, class_id, _ in detections
        ]
        frame = box_annotator.annotate(scene=frame, detections=detections, labels=labels)

        # Trigger zone logic (for counting/density)
        zone.trigger(detections=detections)

        # ----------- COUNT PEOPLE -------------
        total_people = len(detections)

        # ----------- CALCULATE DENSITY -------------
        zone_area_pixels = cv2.contourArea(zone_polygon)
        zone_area_m2 = zone_area_pixels / (PIXELS_PER_METER ** 2)

        if zone_area_m2 == 0:
            density = 0
        else:
            density = total_people / zone_area_m2

        # ----------- CLASSIFY CROWD DENSITY LEVEL -------------
        if density > DENSITY_THRESHOLD:
            density_status = "High Crowd Density"
        else:
            density_status = "Low Crowd Density"

        # ----------- SAVE TO FILE -------------
        with open("crowd_data.txt", "w") as f:
            f.write(f"Total People Count: {total_people}\n")
            f.write(f"Density: {density:.2f} people/m²\n")
            f.write(f"Density Status: {density_status}\n")

        # ----------- DISPLAY INFO ON SCREEN -------------
        if not output:
            cv2.putText(frame, f"People: {total_people}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(frame, f"Density: {density:.2f} people/m²", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
            cv2.putText(frame, f"Status: {density_status}", (30, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (225, 225, 255), 3)

            cv2.imshow("Crowd Density Detection", frame)
            if cv2.waitKey(1) == 27:  # ESC to exit
                break
        else:
            ret, jpeg = cv2.imencode('.jpg', frame)
            yield jpeg.tobytes()

    cap.release()
    cv2.destroyAllWindows()
