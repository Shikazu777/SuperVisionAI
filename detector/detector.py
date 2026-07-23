from ultralytics import YOLO


class VisionDetector:

    def __init__(self):

        self.model = YOLO("models/yolo11n-seg.pt")

        self.names = self.model.names

    def detect(self, frame):

        results = self.model(
            frame,
            verbose=False,
            conf=0.40
        )

        return results