import os
import cv2
import time
import numpy as np

from ai.clip_model import ClipModel
from ai.database import Database


class Learner:

    def __init__(self):

        print("Loading CLIP Learning Model...")

        self.clip = ClipModel()

        print("CLIP Learning Ready.")

        self.db = Database()

        os.makedirs(
            "data/learned_objects",
            exist_ok=True
        )

        self.selected_box = None

        self.last_object = "None"

        self.learning = False

        self.progress = 0

        self.samples_needed = 20

        self.embeddings = []

    # -------------------------------------------------

    def set_box(self, box):

        self.selected_box = box

    # -------------------------------------------------

    def clear_box(self):

        self.selected_box = None

    # -------------------------------------------------

    def get_last_object(self):

        return self.last_object

    # -------------------------------------------------

    def has_selection(self):

        return self.selected_box is not None

    # -------------------------------------------------

    def crop_selected(self, frame):

        if self.selected_box is None:
            return None

        x1, y1, x2, y2 = map(
            int,
            self.selected_box
        )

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
    
        # -------------------------------------------------

    def learn(self, frame, object_name):

        if object_name is None:
            return False

        object_name = object_name.strip()

        if object_name == "":
            return False

        crop = self.crop_selected(frame)

        if crop is None:
            return False

        self.learning = True

        self.progress = 0

        self.embeddings = []

        for i in range(self.samples_needed):

            embedding = self.clip.embedding(crop)

            self.embeddings.append(embedding)

            self.progress = int(
                ((i + 1) / self.samples_needed) * 100
            )

        average_embedding = np.mean(
            self.embeddings,
            axis=0
        )

        norm = np.linalg.norm(
            average_embedding
        )

        if norm != 0:

            average_embedding = (
                average_embedding / norm
            )

        self.db.add(
            object_name,
            average_embedding
        )

        filename = (
            "data/learned_objects/"
            f"{object_name}_{int(time.time())}.png"
        )

        cv2.imwrite(
            filename,
            crop
        )

        self.last_object = object_name

        self.learning = False

        self.progress = 100

        return True

    # -------------------------------------------------

    def is_learning(self):

        return self.learning

    # -------------------------------------------------

    def get_progress(self):

        return self.progress
    
        # -------------------------------------------------

    def draw_selection(self, frame):

        if self.selected_box is None:
            return

        x1, y1, x2, y2 = map(
            int,
            self.selected_box
        )

        color = (0, 220, 255)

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
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            color,
            2
        )

    # -------------------------------------------------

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

        x = frame.shape[1] - pw - 25
        y = frame.shape[0] - ph - 30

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
            "Preview",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2
        )

        if self.learning:

            bar_x = x
            bar_y = y + ph + 12

            bar_w = pw

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + 18),
                (45, 45, 45),
                -1
            )

            filled = int(
                bar_w * self.progress / 100
            )

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + filled, bar_y + 18),
                (0, 220, 255),
                -1
            )

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + 18),
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"Learning... {self.progress}%",
                (bar_x, bar_y + 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )