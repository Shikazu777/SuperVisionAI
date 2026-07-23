from ai.clip_model import ClipModel
from ai.database import Database
import cv2
import time

db = Database()

clip = None

def learn(frame, box):

    global clip

    if clip is None:
        print("Loading CLIP model...")
        clip = ClipModel()
        print("CLIP model loaded.")

    x1, y1, x2, y2 = map(int, box)

    crop = frame[y1:y2, x1:x2]

    cv2.imshow("Crop", crop)

    name = input("Object Name: ")

    if not name:
        return

    embedding = clip.embedding(crop)

    db.add(name, embedding)

    filename = f"data/learned_objects/{name}_{int(time.time())}.png"

    cv2.imwrite(filename, crop)

    print(f"{name} learned successfully.")