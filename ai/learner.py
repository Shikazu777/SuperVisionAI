import os
import time
import cv2

from ai.clip_model import ClipModel
from ai.database import Database


class Learner:

    def __init__(self):

        print("Loading CLIP Learning Model...")

        self.clip = ClipModel()

        print("CLIP Learning Ready.")

        self.db = Database()

        os.makedirs("data/learned_objects", exist_ok=True)

        self.selected_box = None

        self.last_object = "None"

        self.learning = False


    def set_box(self, box):

        self.selected_box = box


    def clear_box(self):

        self.selected_box = None


    def get_last_object(self):

        return self.last_object


    def has_selection(self):

        return self.selected_box is not None


    def crop_selected(self, frame):

        if self.selected_box is None:
            return None

        x1, y1, x2, y2 = map(int, self.selected_box)

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        return crop


    def learn(self, frame, object_name):

        if object_name is None:
            return False

        object_name = object_name.strip()

        if object_name == "":
            return False

        crop = self.crop_selected(frame)

        if crop is None:
            return False

        embedding = self.clip.embedding(crop)

        self.db.add(object_name, embedding)

        filename = (
            f"data/learned_objects/"
            f"{object_name}_{int(time.time())}.png"
        )

        cv2.imwrite(filename, crop)

        self.last_object = object_name

        print(f"Learned : {object_name}")

        return True


    def draw_selection(self, frame):

        if self.selected_box is None:
            return

        x1, y1, x2, y2 = map(int, self.selected_box)

        color = (255, 220, 0)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        cv2.putText(
            frame,
            "SELECTED",
            (x1, y1 - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )


    def draw_preview(self, frame):

        crop = self.crop_selected(frame)

        if crop is None:
            return

        h, w = crop.shape[:2]

        scale = 170 / max(h, w)

        preview = cv2.resize(
            crop,
            (
                int(w * scale),
                int(h * scale)
            )
        )

        ph, pw = preview.shape[:2]

        x = frame.shape[1] - pw - 20
        y = frame.shape[0] - ph - 20

        frame[
            y:y + ph,
            x:x + pw
        ] = preview

        cv2.rectangle(
            frame,
            (x, y),
            (x + pw, y + ph),
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Learning Preview",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )