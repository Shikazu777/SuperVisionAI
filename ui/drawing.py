import cv2
import numpy as np
from ui.colors import COLORS
from utils.config import *

# -----------------------------

def draw_label(img, text, x, y, color):

    (w, h), _ = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        TEXT_SCALE,
        TEXT_THICKNESS
    )

    cv2.rectangle(
        img,
        (x, y-h-18),
        (x+w+18, y),
        (30,30,30),
        -1
    )

    cv2.rectangle(
        img,
        (x, y-h-18),
        (x+w+18, y),
        color,
        2
    )

    cv2.putText(
        img,
        text,
        (x+8,y-8),
        cv2.FONT_HERSHEY_SIMPLEX,
        TEXT_SCALE,
        (255,255,255),
        TEXT_THICKNESS
    )

# -----------------------------

def draw_segmentation(frame, results):

    counts = {}

    if results[0].masks is None:
        return frame, counts

    masks = results[0].masks.xy
    boxes = results[0].boxes

    for mask, box in zip(masks, boxes):

        cls = int(box.cls[0])

        conf = float(box.conf[0])

        name = results[0].names[cls]

        if conf < CONFIDENCE:
            continue

        color = COLORS.get(name, COLORS["unknown"])

        counts[name] = counts.get(name,0)+1

        pts = np.array(mask, np.int32)

        cv2.polylines(
            frame,
            [pts],
            True,
            color,
            BOX_THICKNESS
        )

        x1,y1,x2,y2 = map(int, box.xyxy[0])

        draw_label(
            frame,
            f"{name} {conf:.2f}",
            x1,
            y1,
            color
        )

    return frame, counts

# -----------------------------

def draw_fps(frame,fps):

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,255),
        3
    )

# -----------------------------

def draw_counter(frame,counts):

    y=90

    cv2.putText(
        frame,
        "Detected Objects",
        (20,y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255,255,255),
        3
    )

    y+=40

    for obj in counts:

        cv2.putText(
            frame,
            f"{obj} : {counts[obj]}",
            (20,y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            COLORS.get(obj,(255,255,255)),
            2
        )

        y+=35