from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class Image:
    width: int
    height: int
    pixels: tuple[float, ...]

    def at(self, x: int, y: int) -> float:
        x = min(max(x, 0), self.width - 1)
        y = min(max(y, 0), self.height - 1)
        return self.pixels[y * self.width + x]


def normalize(img: Image) -> Image:
    if not img.pixels:
        return img
    lo, hi = min(img.pixels), max(img.pixels)
    if hi == lo:
        return Image(img.width, img.height, tuple(0.0 for _ in img.pixels))
    return Image(img.width, img.height, tuple((p - lo) / (hi - lo) for p in img.pixels))
