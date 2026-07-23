import cv2
import time

from detector.detector import VisionDetector
from ui.drawing import draw_segmentation, draw_counter, draw_fps
from ai.learner import learn


detector = VisionDetector()

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev_time = time.time()


while True:

    ret, frame = camera.read()

    if not ret:
        break

    results = detector.detect(frame)

    boxes = []

    for box in results[0].boxes:
        boxes.append(box.xyxy[0])

    frame, counts = draw_segmentation(frame, results)

    current = time.time()

    fps = 1 / (current - prev_time)

    prev_time = current

    draw_fps(frame, fps)

    draw_counter(frame, counts)

    width = frame.shape[1]
    height = frame.shape[0]

    panel_x = width - 250

    cv2.rectangle(
        frame,
        (panel_x, 0),
        (width, height),
        (40, 40, 40),
        -1
    )

    cv2.putText(
        frame,
        "FUNCTIONS",
        (panel_x + 20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    options = [
        "[N] Learn Object",
        "[S] Screenshot",
        "[R] Reset Database",
        "[L] View Learned",
        "[C] Clear Logs",
        "[Q] Quit"
    ]

    y = 90

    for item in options:

        cv2.putText(
            frame,
            item,
            (panel_x + 15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        y += 45

    cv2.imshow("SmartVisionAI", frame)

    key = cv2.waitKey(1)

    print(key)

    if key == ord("q"):
        break

    elif key == ord("s"):

        filename = f"screenshots/{int(time.time())}.png"

        cv2.imwrite(filename, frame)

        print("Screenshot Saved")

    elif key == ord("n"):

        if len(boxes) > 0:
            learn(frame, boxes[0])

        else:
            print("No object detected.")

camera.release()
cv2.destroyAllWindows()