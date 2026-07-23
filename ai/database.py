import json
import os
import numpy as np


DATABASE = "data/database.json"

EMBEDDING_FOLDER = "data/embeddings"


class Database:

    def __init__(self):

        os.makedirs(EMBEDDING_FOLDER, exist_ok=True)

        if not os.path.exists(DATABASE):

            with open(DATABASE, "w") as f:

                json.dump({}, f)

    def load(self):

        with open(DATABASE) as f:

            return json.load(f)

    def save(self, data):

        with open(DATABASE, "w") as f:

            json.dump(data, f, indent=4)

    def add(self, name, embedding):

        data = self.load()

        filename = f"{name}.npy"

        np.save(

            os.path.join(
                EMBEDDING_FOLDER,
                filename
            ),

            embedding

        )

        data[name] = filename

        self.save(data)