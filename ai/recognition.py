import os
import numpy as np

from ai.clip_model import ClipModel
from ai.database import Database


class Recognizer:

    def __init__(self, threshold=0.82):

        self.threshold = threshold

        self.db = Database()

        print("Loading CLIP Recognition Model...")

        self.clip = ClipModel()

        print("CLIP Ready.")

        self.embeddings = {}

        self.load_database()


    def load_database(self):

        self.embeddings.clear()

        data = self.db.load()

        for name, filename in data.items():

            path = os.path.join(
                "data",
                "embeddings",
                filename
            )

            if os.path.exists(path):

                try:

                    embedding = np.load(path)

                    self.embeddings[name] = embedding

                except Exception as e:

                    print(f"Failed loading {name}: {e}")


    def reload(self):

        self.load_database()


    def cosine_similarity(self, a, b):

        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)

        denom = np.linalg.norm(a) * np.linalg.norm(b)

        if denom == 0:
            return 0

        return float(np.dot(a, b) / denom)


    def recognize(self, crop):

        if crop is None:
            return None, 0

        if crop.size == 0:
            return None, 0

        if len(self.embeddings) == 0:
            return None, 0

        try:

            embedding = self.clip.embedding(crop)

        except Exception:

            return None, 0

        best_name = None

        best_score = -1

        for name, saved_embedding in self.embeddings.items():

            score = self.cosine_similarity(
                embedding,
                saved_embedding
            )

            if score > best_score:

                best_score = score

                best_name = name

        if best_score >= self.threshold:

            return best_name, best_score

        return None, best_score


    def database_size(self):

        return len(self.embeddings)


    def list_objects(self):

        return list(self.embeddings.keys())


    def remove(self, name):

        data = self.db.load()

        if name not in data:
            return False

        filename = data[name]

        path = os.path.join(
            "data",
            "embeddings",
            filename
        )

        if os.path.exists(path):

            os.remove(path)

        del data[name]

        self.db.save(data)

        self.reload()

        return True


    def clear(self):

        data = self.db.load()

        for filename in data.values():

            path = os.path.join(
                "data",
                "embeddings",
                filename
            )

            if os.path.exists(path):

                os.remove(path)

        self.db.save({})

        self.reload()