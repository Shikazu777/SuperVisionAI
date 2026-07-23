import open_clip
import torch
from PIL import Image
import numpy as np


class ClipModel:

    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k"
        )

        self.model.to(self.device)

    def embedding(self, image):

        image = Image.fromarray(image)

        image = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():

            features = self.model.encode_image(image)

            features /= features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy()[0]