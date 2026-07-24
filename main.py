import os
import cv2
import time
import math

from detector.detector import VisionDetector

from ai.learner import Learner
from ai.recognition import Recognizer

from ui.popup import Popup
from ui.notifications import Notifications

from ui.drawing import (
    draw_segmentation,
    draw_counter,
    draw_fps,
    draw_hud,
    highlight_selected
)

# --------------------------------------------------
# Create folders
# --------------------------------------------------

os.makedirs("screenshots", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# --------------------------------------------------
# Initialize
# --------------------------------------------------

detector = VisionDetector()

learner = Learner()

recognizer = Recognizer()

popup = Popup()

notifications = Notifications()

# --------------------------------------------------
# Camera
# --------------------------------------------------

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# --------------------------------------------------
# Variables
# --------------------------------------------------

prev_time = time.time()

fps = 0

detections = []

selected_box = None

selected_index = -1

current_frame = None

window_name = "SmartVisionAI"

# --------------------------------------------------
# Mouse Callback
# --------------------------------------------------

def mouse_callback(event, x, y, flags, param):

    global selected_box
    global selected_index
    global detections

    if event == cv2.EVENT_MOUSEWHEEL:

        if flags > 0:
            notifications.scroll_up()
        else:
            notifications.scroll_down()

        return

    if popup.is_open():
        return

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if len(detections) == 0:
        return

    best_distance = 999999

    best_box = None

    best_index = -1

    for index, detection in enumerate(detections):

        x1, y1, x2, y2 = detection["box"]

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        distance = math.sqrt(
            (cx - x) ** 2 +
            (cy - y) ** 2
        )

        if distance < best_distance:

            best_distance = distance

            best_box = detection["box"]

            best_index = index

    selected_box = best_box

    selected_index = best_index

    learner.set_box(best_box)


# --------------------------------------------------
# Window
# --------------------------------------------------

cv2.namedWindow(window_name)

cv2.setMouseCallback(
    window_name,
    mouse_callback
)

# --------------------------------------------------
# Main Loop
# --------------------------------------------------

while True:

    ret, frame = camera.read()

    if not ret:
        break

    current_frame = frame.copy()

    # ----------------------------------------------

    results = detector.detect(frame)

    frame, counts, detections = draw_segmentation(
        frame,
        results,
        recognizer
    )

    # ----------------------------------------------

    if selected_box is not None:

        highlight_selected(
            frame,
            selected_box
        )

        learner.draw_selection(frame)

        learner.draw_preview(frame)

    # ----------------------------------------------

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    # ----------------------------------------------

    draw_fps(
        frame,
        fps
    )

    draw_counter(
        frame,
        counts
    )

    draw_hud(
        frame,
        fps,
        counts,
        learner,
        recognizer
    )

    notifications.draw(frame)

    popup.draw(frame)

    cv2.imshow(
        window_name,
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if popup.is_open():

        popup.handle_key(key)

        if popup.has_result():

            object_name = popup.get_result()

            success = learner.learn(
                current_frame,
                object_name
            )

            if success:

                recognizer.reload()

                notifications.add(
                    f"Learned: {object_name}"
                )

        continue
    
        # ----------------------------------------------
    # Quit
    # ----------------------------------------------

    if key == ord("q"):

        break

    # ----------------------------------------------
    # Screenshot
    # ----------------------------------------------

    elif key == ord("s"):

        filename = (
            f"screenshots/"
            f"{int(time.time())}.png"
        )

        cv2.imwrite(
            filename,
            current_frame
        )

        notifications.add(
            "Screenshot Saved"
        )

    # ----------------------------------------------
    # Learn Object
    # ----------------------------------------------

    elif key == ord("n"):

        if learner.has_selection():

            popup.open()

        else:

            notifications.add(
                "Select an object first"
            )

    # ----------------------------------------------
    # Library
    # ----------------------------------------------

    elif key == ord("l"):

        objects = recognizer.list_objects()

        if len(objects) == 0:

            notifications.add(
                "Library Empty"
            )

        else:

            notifications.add(
                f"{len(objects)} Objects Loaded"
            )

            print("\n========== LIBRARY ==========")

            for index, name in enumerate(objects, start=1):

                print(f"{index}. {name}")

            print("=============================\n")

    # ----------------------------------------------
    # Clear Database
    # ----------------------------------------------

    elif key == ord("c"):

        recognizer.clear()

        learner.last_object = "None"

        notifications.add(
            "Recognition Database Cleared"
        )
        
        # --------------------------------------------------
# Cleanup
# --------------------------------------------------

camera.release()

cv2.destroyAllWindows()