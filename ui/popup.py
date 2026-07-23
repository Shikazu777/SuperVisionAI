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

    # ------------------------------

    def open(self):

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

        if key == 13 or key == 10:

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

        if key == 8 or key == 127:

            if len(self.value):

                self.value = self.value[:-1]

            return

        # SPACE

        if key == 32:

            self.value += " "

            return

        # LETTERS / NUMBERS

        if 32 <= key <= 126:

            self.value += chr(key)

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

            0.45,

            frame,

            0.55,

            0,

            frame

        )

        box_w = 560

        box_h = 230

        x = (w - box_w) // 2

        y = (h - box_h) // 2

        cv2.rectangle(

            frame,

            (x, y),

            (x + box_w, y + box_h),

            (248, 248, 248),

            -1

        )

        cv2.rectangle(

            frame,

            (x, y),

            (x + box_w, y + box_h),

            (180, 180, 180),

            2

        )

        cv2.putText(

            frame,

            self.title,

            (x + 30, y + 45),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.9,

            (30, 30, 30),

            2

        )

        cv2.putText(

            frame,

            self.placeholder,

            (x + 30, y + 90),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (100, 100, 100),

            2

        )

        cv2.rectangle(

            frame,

            (x + 25, y + 105),

            (x + box_w - 25, y + 165),

            (255, 255, 255),

            -1

        )

        cv2.rectangle(

            frame,

            (x + 25, y + 105),

            (x + box_w - 25, y + 165),

            (150, 150, 150),

            2

        )

        cursor = "_"

        cv2.putText(

            frame,

            self.value + cursor,

            (x + 40, y + 145),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.9,

            (20, 20, 20),

            2

        )

        cv2.putText(

            frame,

            "ENTER  Save",

            (x + 30, y + 205),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (30, 120, 255),

            2

        )

        cv2.putText(

            frame,

            "ESC  Cancel",

            (x + 250, y + 205),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (0, 80, 220),

            2

        )