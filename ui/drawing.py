import cv2
import numpy as np

from ui.colors import COLORS
from utils.config import *


# ----------------------------------------------------
# Glass Panel
# ----------------------------------------------------

def glass_panel(frame, x1, y1, x2, y2):

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (35, 35, 35),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.30,
        frame,
        0.70,
        0,
        frame
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (180, 180, 180),
        1
    )


# ----------------------------------------------------
# Rounded Label
# ----------------------------------------------------

def draw_label(frame, text, x, y, color):

    (w, h), _ = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        2
    )

    cv2.rectangle(
        frame,
        (x, y - h - 18),
        (x + w + 24, y + 4),
        (35, 35, 35),
        -1
    )

    cv2.rectangle(
        frame,
        (x, y - h - 18),
        (x + w + 24, y + 4),
        color,
        2
    )

    cv2.putText(
        frame,
        text,
        (x + 10, y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255, 255, 255),
        2
    )


# ----------------------------------------------------
# Segmentation
# ----------------------------------------------------

def draw_segmentation(frame, results, recognizer=None):

    counts = {}

    detections = []

    if results[0].masks is None:
        return frame, counts, detections

    masks = results[0].masks.xy

    boxes = results[0].boxes

    for mask, box in zip(masks, boxes):

        cls = int(box.cls[0])

        conf = float(box.conf[0])

        if conf < CONFIDENCE:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        crop = frame[y1:y2, x1:x2]

        label = results[0].names[cls]

        if recognizer is not None:

            learned, score = recognizer.recognize(crop)

            if learned is not None:

                label = learned.upper()

        color = COLORS.get(
            label.lower(),
            (255, 255, 255)
        )

        pts = np.array(mask, np.int32)

        cv2.polylines(
            frame,
            [pts],
            True,
            color,
            3
        )

        draw_label(
            frame,
            f"{label} {conf:.2f}",
            x1,
            y1,
            color
        )

        counts[label] = counts.get(label, 0) + 1

        detections.append({

            "box": (x1, y1, x2, y2),

            "label": label,

            "confidence": conf

        })

    return frame, counts, detections


# ----------------------------------------------------
# FPS
# ----------------------------------------------------

def draw_fps(frame, fps):

    cv2.putText(

        frame,

        f"{int(fps)} FPS",

        (25, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.9,

        (255, 255, 255),

        2

    )


# ----------------------------------------------------
# Object Counter
# ----------------------------------------------------

def draw_counter(frame, counts):

    glass_panel(
        frame,
        20,
        65,
        250,
        230
    )

    cv2.putText(

        frame,

        "Objects",

        (40, 95),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.8,

        (255, 255, 255),

        2

    )

    y = 130

    for obj in counts:

        cv2.putText(

            frame,

            f"{obj} : {counts[obj]}",

            (40, y),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            COLORS.get(obj.lower(), (255,255,255)),

            2

        )

        y += 30
        
        # ----------------------------------------------------
# Right Side HUD
# ----------------------------------------------------

def draw_hud(
    frame,
    fps,
    counts,
    learner=None,
    recognizer=None
):

    h, w = frame.shape[:2]

    panel_w = 260

    x = w - panel_w - 20

    glass_panel(
        frame,
        x,
        20,
        w - 20,
        390
    )

    cv2.putText(
        frame,
        "SMARTVISION AI",
        (x + 18, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )

    cv2.line(
        frame,
        (x + 15,65),
        (w - 35,65),
        (120,120,120),
        1
    )

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (x + 20,95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        f"Objects : {sum(counts.values())}",
        (x + 20,125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255,255,255),
        2
    )

    learned = 0

    if recognizer is not None:
        learned = recognizer.database_size()

    cv2.putText(
        frame,
        f"Learned : {learned}",
        (x + 20,155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255,255,255),
        2
    )

    cv2.line(
        frame,
        (x + 15,175),
        (w - 35,175),
        (120,120,120),
        1
    )

    cv2.putText(
        frame,
        "Controls",
        (x + 20,205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    controls = [

        "N  Learn",

        "S  Screenshot",

        "L  Library",

        "C  Clear",

        "Q  Quit"

    ]

    y = 235

    for item in controls:

        cv2.putText(
            frame,
            item,
            (x + 20,y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (210,210,210),
            2
        )

        y += 30

    cv2.line(
        frame,
        (x + 15,385),
        (w - 35,385),
        (120,120,120),
        1
    )

    status_y = 420

    cv2.putText(
        frame,
        "Status",
        (x + 20,status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255,255,255),
        2
    )

    status_y += 35

    cv2.circle(
        frame,
        (x + 28,status_y-6),
        6,
        (0,220,0),
        -1
    )

    cv2.putText(
        frame,
        "Camera",
        (x + 45,status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255,255,255),
        2
    )

    status_y += 30

    cv2.circle(
        frame,
        (x + 28,status_y-6),
        6,
        (0,220,0),
        -1
    )

    cv2.putText(
        frame,
        "YOLO",
        (x + 45,status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255,255,255),
        2
    )

    status_y += 30

    color = (180,180,180)

    if recognizer is not None:
        color = (0,220,0)

    cv2.circle(
        frame,
        (x + 28,status_y-6),
        6,
        color,
        -1
    )

    cv2.putText(
        frame,
        "CLIP",
        (x + 45,status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255,255,255),
        2
    )

    if learner is not None:

        last = learner.get_last_object()

        cv2.putText(
            frame,
            "Last Learned",
            (x + 20,560),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255,255,255),
            2
        )

        cv2.putText(
            frame,
            last,
            (x + 20,590),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0,220,255),
            2
        )


# ----------------------------------------------------
# Selected Object
# ----------------------------------------------------

def highlight_selected(frame, box):

    if box is None:
        return

    x1,y1,x2,y2 = map(int, box)

    cv2.rectangle(
        frame,
        (x1,y1),
        (x2,y2),
        (255,220,0),
        3
    )

    cv2.putText(
        frame,
        "SELECTED",
        (x1,y1-12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,220,0),
        2
    )