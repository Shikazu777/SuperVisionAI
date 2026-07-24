import time
import cv2


class Notifications:

    def __init__(self):

        self.messages = []

        self.max_messages = 5

        self.duration = 4.0

        self.scroll = 0


    def add(self, text):

        self.messages.insert(0, {
            "text": text,
            "time": time.time()
        })

        if len(self.messages) > 100:
            self.messages = self.messages[:100]


    def clear(self):

        self.messages.clear()


    def scroll_up(self):

        if self.scroll < max(0, len(self.messages) - self.max_messages):
            self.scroll += 1


    def scroll_down(self):

        if self.scroll > 0:
            self.scroll -= 1


    def draw(self, frame):

        now = time.time()

        self.messages = [
            m for m in self.messages
            if now - m["time"] < self.duration
        ]

        visible = self.messages[
            self.scroll:
            self.scroll + self.max_messages
        ]

        x = 20
        y = 20

        for msg in visible:

            age = now - msg["time"]

            alpha = max(0.25, 1 - age / self.duration)

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (x, y),
                (430, y + 36),
                (30, 30, 30),
                -1
            )

            cv2.addWeighted(
                overlay,
                alpha * 0.55,
                frame,
                1 - alpha * 0.55,
                0,
                frame
            )

            cv2.rectangle(
                frame,
                (x, y),
                (430, y + 36),
                (0, 220, 255),
                1
            )

            cv2.putText(
                frame,
                msg["text"],
                (x + 12, y + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2
            )

            y += 45