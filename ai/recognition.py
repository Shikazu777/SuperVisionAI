import os
import time
import numpy as np

from ai.clip_model import ClipModel
from ai.database import Database


class Recognizer:

    def __init__(self, threshold=0.80):

        self.threshold = threshold

        self.db = Database()

        print("Loading CLIP Recognition Model...")

        self.clip = ClipModel()

        print("CLIP Ready.")

        self.embeddings = {}

        self.cache = {}

        self.cache_timeout = 0.60

        self.last_cleanup = time.time()

        self.load_database()

    # -------------------------------------------------

    def load_database(self):

        self.embeddings.clear()

        data = self.db.load()

        for name, filename in data.items():

            path = os.path.join(
                "data",
                "embeddings",
                filename
            )

            if not os.path.exists(path):
                continue

            try:

                embedding = np.load(path)

                if embedding.ndim > 1:
                    embedding = embedding.mean(axis=0)

                embedding = embedding.astype(np.float32)

                norm = np.linalg.norm(embedding)

                if norm != 0:
                    embedding = embedding / norm

                self.embeddings[name] = embedding

            except Exception as e:

                print(f"Failed loading {name}: {e}")

    # -------------------------------------------------

    def reload(self):

        self.cache.clear()

        self.load_database()

    # -------------------------------------------------

    def cosine_similarity(self, a, b):

        a = np.asarray(a, dtype=np.float32)

        b = np.asarray(b, dtype=np.float32)

        denom = np.linalg.norm(a) * np.linalg.norm(b)

        if denom == 0:
            return 0.0

        return float(np.dot(a, b) / denom)

    # -------------------------------------------------

    def _cleanup_cache(self):

        now = time.time()

        if now - self.last_cleanup < 2:
            return

        self.last_cleanup = now

        expired = []

        for key, value in self.cache.items():

            if now - value["time"] > self.cache_timeout:
                expired.append(key)

        for key in expired:
            del self.cache[key]
            
                # -------------------------------------------------

    def recognize(self, crop):

        if crop is None:
            return None, 0.0

        if crop.size == 0:
            return None, 0.0

        if len(self.embeddings) == 0:
            return None, 0.0

        self._cleanup_cache()

        h, w = crop.shape[:2]

        cache_key = (
            h // 10,
            w // 10
        )

        if cache_key in self.cache:

            item = self.cache[cache_key]

            if time.time() - item["time"] < self.cache_timeout:

                return (
                    item["name"],
                    item["score"]
                )

        try:

            embedding = self.clip.embedding(crop)

        except Exception:

            return None, 0.0

        embedding = embedding.astype(np.float32)

        norm = np.linalg.norm(embedding)

        if norm != 0:
            embedding = embedding / norm

        best_name = None

        best_score = -1.0

        for name, saved_embedding in self.embeddings.items():

            score = float(
                np.dot(
                    embedding,
                    saved_embedding
                )
            )

            if score > best_score:

                best_score = score

                best_name = name

        if best_score >= self.threshold:

            self.cache[cache_key] = {

                "name": best_name,

                "score": best_score,

                "time": time.time()

            }

            return best_name, best_score

        return None, best_score

    # -------------------------------------------------

    def database_size(self):

        return len(self.embeddings)

    # -------------------------------------------------

    def list_objects(self):

        return sorted(
            self.embeddings.keys()
        )
        
            # -------------------------------------------------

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

            try:
                os.remove(path)
            except Exception:
                pass

        del data[name]

        self.db.save(data)

        self.reload()

        return True

    # -------------------------------------------------

    def clear(self):

        data = self.db.load()

        for filename in data.values():

            path = os.path.join(
                "data",
                "embeddings",
                filename
            )

            if os.path.exists(path):

                try:
                    os.remove(path)
                except Exception:
                    pass

        self.db.save({})

        self.cache.clear()

        self.reload()

    # -------------------------------------------------

    def has_object(self, name):

        return name in self.embeddings

    # -------------------------------------------------

    def get_objects(self):

        return sorted(self.embeddings.keys())

    # -------------------------------------------------

    def get_best_match(self, crop):

        name, score = self.recognize(crop)

        return {
            "name": name,
            "score": score
        }