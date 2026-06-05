from __future__ import annotations

import argparse
from .image import Image, normalize
from .features import histogram


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="visionlab")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args(argv)
    if args.demo:
        img = normalize(Image(2, 2, (0, 10, 20, 30)))
        print(histogram(img))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
