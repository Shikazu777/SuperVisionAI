import cv2


class Popup:

    def __init__(self):

        self.visible = False

        self.title = "Learn Object"

        self.placeholder = "Enter Object Name"

        self.value = ""

        self.result = None

        self.finished = False

        self.cancelled = False

        self.max_length = 32

    # ------------------------------

    def open(self):

        if self.visible:
            return

        self.visible = True

        self.finished = False

        self.cancelled = False

        self.result = None

        self.value = ""

    # ------------------------------

    def close(self):

        self.visible = False

    # ------------------------------

    def is_open(self):

        return self.visible

    # ------------------------------

    def handle_key(self, key):

        if not self.visible:
            return

        if key == -1:
            return

        # ENTER

        if key in (10, 13):

            text = self.value.strip()

            if text != "":

                self.result = text

                self.finished = True

                self.visible = False

            return

        # ESC

        if key == 27:

            self.cancelled = True

            self.visible = False

            return

        # BACKSPACE

        if key in (8, 127):

            if len(self.value):

                self.value = self.value[:-1]

            return

        # SPACE

        if key == 32:

            if len(self.value) < self.max_length:

                self.value += " "

            return

        # Ignore special keys completely

        if key < 32 or key > 126:
            return

        # Only letters and numbers

        ch = chr(key)

        if ch.isalnum() or ch in "_- ":

            if len(self.value) < self.max_length:

                self.value += ch

    # ------------------------------

    def has_result(self):

        return self.finished

    # ------------------------------

    def get_result(self):

        self.finished = False

        return self.result
    
        # ------------------------------

    def draw(self, frame):

        if not self.visible:
            return

        h, w = frame.shape[:2]

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (w, h),
            (0, 0, 0),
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

        box_w = 620
        box_h = 240

        x = (w - box_w) // 2
        y = (h - box_h) // 2

        cv2.rectangle(
            frame,
            (x, y),
            (x + box_w, y + box_h),
            (35, 35, 35),
            -1
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x + box_w, y + box_h),
            (0, 220, 255),
            2
        )

        cv2.putText(
            frame,
            self.title,
            (x + 25, y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            self.placeholder,
            (x + 25, y + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (180, 180, 180),
            2
        )

        cv2.rectangle(
            frame,
            (x + 25, y + 95),
            (x + box_w - 25, y + 160),
            (20, 20, 20),
            -1
        )

        cv2.rectangle(
            frame,
            (x + 25, y + 95),
            (x + box_w - 25, y + 160),
            (120, 120, 120),
            2
        )

        cursor = "_" if (cv2.getTickCount() // 500000000) % 2 == 0 else ""

        cv2.putText(
            frame,
            self.value + cursor,
            (x + 40, y + 138),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"{len(self.value)}/{self.max_length}",
            (x + box_w - 110, y + 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1
        )

        cv2.putText(
            frame,
            "[ENTER] Save",
            (x + 30, y + 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 220, 0),
            2
        )

        cv2.putText(
            frame,
            "[ESC] Cancel",
            (x + 250, y + 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 180, 255),
            2
        )