from __future__ import annotations

from .image import Image


def histogram(img: Image, bins: int = 8) -> tuple[float, ...]:
    counts = [0] * bins
    for p in img.pixels:
        idx = min(bins - 1, max(0, int(p * bins)))
        counts[idx] += 1
    total = len(img.pixels) or 1
    return tuple(c / total for c in counts)


def l2(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((x-y)**2 for x,y in zip(a,b)) ** 0.5
