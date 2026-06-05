from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .features import histogram, l2
from .image import Image

@dataclass
class KNNImageClassifier:
    k: int = 3
    samples: list[tuple[tuple[float, ...], str]] | None = None

    def fit(self, images: list[Image], labels: list[str]) -> "KNNImageClassifier":
        self.samples = [(histogram(img), label) for img, label in zip(images, labels)]
        return self

    def predict_one(self, image: Image) -> str:
        if not self.samples:
            raise ValueError('classifier is not fitted')
        feat = histogram(image)
        nearest = sorted((l2(feat, f), label) for f, label in self.samples)[:self.k]
        return Counter(label for _, label in nearest).most_common(1)[0][0]

    def predict(self, images: list[Image]) -> list[str]:
        return [self.predict_one(img) for img in images]
