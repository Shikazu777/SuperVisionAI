import json
import os
import numpy as np

DATABASE = "data/database.json"
EMBEDDING_FOLDER = "data/embeddings"


class Database:

    def __init__(self):

        os.makedirs(
            EMBEDDING_FOLDER,
            exist_ok=True
        )

        if not os.path.exists(DATABASE):

            with open(DATABASE, "w") as f:
                json.dump({}, f)

    # ---------------------------------------

    def load(self):

        with open(DATABASE) as f:
            return json.load(f)

    # ---------------------------------------

    def save(self, data):

        with open(DATABASE, "w") as f:

            json.dump(
                data,
                f,
                indent=4
            )

    # ---------------------------------------

    def object_folder(self, name):

        folder = os.path.join(
            EMBEDDING_FOLDER,
            name
        )

        os.makedirs(
            folder,
            exist_ok=True
        )

        return folder
    
        # ---------------------------------------

    def add(self, name, embedding):

        data = self.load()

        folder = self.object_folder(name)

        existing = []

        for file in os.listdir(folder):

            if file.endswith(".npy"):

                try:
                    existing.append(
                        int(
                            os.path.splitext(file)[0]
                        )
                    )

                except ValueError:
                    pass

        next_id = 1

        if existing:
            next_id = max(existing) + 1

        filename = f"{next_id}.npy"

        np.save(
            os.path.join(folder, filename),
            embedding
        )

        if name not in data:

            data[name] = {
                "folder": name
            }

        self.save(data)
        
            # ---------------------------------------

    def get_embeddings(self, name):

        folder = os.path.join(
            EMBEDDING_FOLDER,
            name
        )

        if not os.path.exists(folder):
            return []

        embeddings = []

        files = sorted(
            os.listdir(folder)
        )

        for file in files:

            if not file.endswith(".npy"):
                continue

            try:

                embedding = np.load(
                    os.path.join(folder, file)
                )

                embeddings.append(embedding)

            except Exception:
                pass

        return embeddings

    # ---------------------------------------

    def get_object_names(self):

        data = self.load()

        return sorted(data.keys())

    # ---------------------------------------

    def remove(self, name):

        data = self.load()

        if name not in data:
            return False

        folder = os.path.join(
            EMBEDDING_FOLDER,
            name
        )

        if os.path.exists(folder):

            for file in os.listdir(folder):

                try:

                    os.remove(
                        os.path.join(folder, file)
                    )

                except Exception:
                    pass

            try:
                os.rmdir(folder)
            except Exception:
                pass

        del data[name]

        self.save(data)

        return True

    # ---------------------------------------

    def clear(self):

        for name in self.get_object_names():

            self.remove(name)

    # ---------------------------------------

    def exists(self, name):

        data = self.load()

        return name in data

    # ---------------------------------------

    def count(self):

        return len(
            self.get_object_names()
        )