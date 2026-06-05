from __future__ import annotations

import math
from .image import Image


def convolve(img: Image, kernel: list[list[float]]) -> Image:
    k = len(kernel); r = k // 2
    out = []
    for y in range(img.height):
        for x in range(img.width):
            s = 0.0
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    s += img.at(x + dx, y + dy) * kernel[dy + r][dx + r]
            out.append(s)
    return Image(img.width, img.height, tuple(out))


def sobel_edges(img: Image) -> Image:
    gx = convolve(img, [[-1,0,1],[-2,0,2],[-1,0,1]])
    gy = convolve(img, [[-1,-2,-1],[0,0,0],[1,2,1]])
    return Image(img.width, img.height, tuple(math.hypot(a,b) for a,b in zip(gx.pixels, gy.pixels)))
