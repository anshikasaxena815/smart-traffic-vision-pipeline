import cv2
import supervision as sv
from ultralytics import YOLO
from src.database import log_vehicle

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

class TrafficProcessor:
    def __init__(self, model_path="yolo11n.onnx", line_y_ratio=0.6):
        self.model = YOLO(model_path, task="detect")
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
        self.line_zone = None
        self.line_annotator = sv.LineZoneAnnotator(thickness=2, text_thickness=1, text_scale=0.6)
        self.line_y_ratio = line_y_ratio
        self.logged_ids = set()

    def process_frame(self, frame):
        h, w, _ = frame.shape
        if self.line_zone is None:
            line_y = int(h * self.line_y_ratio)
            start = sv.Point(0, line_y)
            end = sv.Point(w, line_y)
            self.line_zone = sv.LineZone(start=start, end=end)

        # Ultralytics built-in ByteTrack tracking
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )[0]

        detections = sv.Detections.from_ultralytics(results)

        # Agar frame mein koi vehicle detect aur track hua hai
        if detections.tracker_id is not None:
            crossed_in, crossed_out = self.line_zone.trigger(detections)

            for i, tracker_id in enumerate(detections.tracker_id):
                tid = int(tracker_id)
                if tid not in self.logged_ids:
                    cls_name = VEHICLE_CLASSES[int(detections.class_id[i])]
                    if crossed_in[i]:
                        log_vehicle(tid, cls_name, "IN")
                        self.logged_ids.add(tid)
                    elif crossed_out[i]:
                        log_vehicle(tid, cls_name, "OUT")
                        self.logged_ids.add(tid)

            labels = [
                f"#{int(tid)} {VEHICLE_CLASSES[int(cid)]}"
                for tid, cid in zip(detections.tracker_id, detections.class_id)
            ]
            annotated_frame = self.box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated_frame = self.label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        else:
            annotated_frame = frame.copy()

        annotated_frame = self.line_annotator.annotate(annotated_frame, line_counter=self.line_zone)

        return annotated_frame, self.line_zone.in_count, self.line_zone.out_count