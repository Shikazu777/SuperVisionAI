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
        (28, 28, 28),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.35,
        frame,
        0.65,
        0,
        frame
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (90, 220, 255),
        1
    )


# ----------------------------------------------------
# Modern Label
# ----------------------------------------------------

def draw_label(frame, text, x, y, color):

    (w, h), _ = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        2
    )

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x, y - h - 18),
        (x + w + 24, y + 6),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.55,
        frame,
        0.45,
        0,
        frame
    )

    cv2.rectangle(
        frame,
        (x, y - h - 18),
        (x + w + 24, y + 6),
        color,
        2
    )

    cv2.putText(
        frame,
        text,
        (x + 10, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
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

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )

        crop = frame[
            y1:y2,
            x1:x2
        ]

        label = results[0].names[cls]

        similarity = None

        if recognizer is not None:

            learned, score = recognizer.recognize(crop)

            if learned is not None:

                label = learned.upper()

                similarity = score

        color = COLORS.get(
            label.lower(),
            (255, 255, 255)
        )

        pts = np.array(
            mask,
            np.int32
        )

        overlay = frame.copy()

        cv2.fillPoly(
            overlay,
            [pts],
            color
        )

        cv2.addWeighted(
            overlay,
            0.18,
            frame,
            0.82,
            0,
            frame
        )

        cv2.polylines(
            frame,
            [pts],
            True,
            color,
            2
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        if similarity is None:

            draw_label(
                frame,
                f"{label} {conf:.2f}",
                x1,
                y1,
                color
            )

        else:

            draw_label(
                frame,
                f"{label} {similarity:.2f}",
                x1,
                y1,
                color
            )

        counts[label] = (
            counts.get(label, 0) + 1
        )

        detections.append({

            "box": (
                x1,
                y1,
                x2,
                y2
            ),

            "label": label,

            "confidence": conf

        })

    return frame, counts, detections

# ----------------------------------------------------
# FPS
# ----------------------------------------------------

def draw_fps(frame, fps):

    glass_panel(
        frame,
        18,
        15,
        155,
        55
    )

    cv2.putText(
        frame,
        f"{int(fps)} FPS",
        (32, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255,255,255),
        2
    )


# ----------------------------------------------------
# Object Counter
# ----------------------------------------------------

def draw_counter(frame, counts):

    height = max(
        110,
        45 + len(counts) * 28
    )

    glass_panel(
        frame,
        18,
        70,
        250,
        70 + height
    )

    cv2.putText(
        frame,
        "Detected",
        (35,98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255,255,255),
        2
    )

    y = 130

    for name, value in counts.items():

        color = COLORS.get(
            name.lower(),
            (255,255,255)
        )

        cv2.circle(
            frame,
            (38,y-6),
            5,
            color,
            -1
        )

        cv2.putText(
            frame,
            f"{name}: {value}",
            (52,y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240,240,240),
            2
        )

        y += 28


# ----------------------------------------------------
# Right HUD
# ----------------------------------------------------

def draw_hud(
    frame,
    fps,
    counts,
    learner=None,
    recognizer=None
):

    h, w = frame.shape[:2]

    panel_w = 270

    x = w - panel_w - 20

    glass_panel(
        frame,
        x,
        20,
        w-20,
        365
    )

    cv2.putText(
        frame,
        "SMARTVISION AI",
        (x+18,48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255,255,255),
        2
    )

    cv2.line(
        frame,
        (x+15,60),
        (w-35,60),
        (100,100,100),
        1
    )

    cv2.putText(
        frame,
        f"FPS          : {int(fps)}",
        (x+20,92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        f"Objects      : {sum(counts.values())}",
        (x+20,122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255,255,255),
        2
    )

    learned = 0

    if recognizer is not None:
        learned = recognizer.database_size()

    cv2.putText(
        frame,
        f"Library      : {learned}",
        (x+20,152),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255,255,255),
        2
    )

    last = "None"

    if learner is not None:
        last = learner.get_last_object()

    cv2.putText(
        frame,
        "Last Learned",
        (x+20,195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0,220,255),
        2
    )

    cv2.putText(
        frame,
        last,
        (x+20,225),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255,255,255),
        2
    )

    cv2.line(
        frame,
        (x+15,245),
        (w-35,245),
        (100,100,100),
        1
    )

    controls = [
        "N  Learn",
        "S  Screenshot",
        "L  Library",
        "C  Clear Library",
        "Q  Quit"
    ]

    y = 275

    for item in controls:

        cv2.putText(
            frame,
            item,
            (x+20,y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (220,220,220),
            2
        )

        y += 28
        
        # ----------------------------------------------------
# Selected Object
# ----------------------------------------------------

def highlight_selected(frame, box):

    if box is None:
        return

    x1, y1, x2, y2 = map(int, box)

    color = (0, 220, 255)

    length = 22
    thickness = 3

    # Top Left
    cv2.line(frame, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + length), color, thickness)

    # Top Right
    cv2.line(frame, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + length), color, thickness)

    # Bottom Left
    cv2.line(frame, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - length), color, thickness)

    # Bottom Right
    cv2.line(frame, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - length), color, thickness)

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        color,
        -1
    )

    cv2.addWeighted(
        overlay,
        0.08,
        frame,
        0.92,
        0,
        frame
    )

    text = "SELECTED"

    (tw, th), _ = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        2
    )

    cv2.rectangle(
        frame,
        (x1, y1 - 34),
        (x1 + tw + 18, y1 - 5),
        (20, 20, 20),
        -1
    )

    cv2.rectangle(
        frame,
        (x1, y1 - 34),
        (x1 + tw + 18, y1 - 5),
        color,
        2
    )

    cv2.putText(
        frame,
        text,
        (x1 + 8, y1 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )
    
    
    