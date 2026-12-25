"""Make the web demo's pictures and record what Python makes of a small crop.

    python tools/export_demo.py

Writes the three sample images and a drawn still life to docs/data, and
tests/web/expected.json, which the browser's filters are compared with.

The still life is drawn by the small ray tracer below: three balls on a tiled
floor, with soft shadows and reflections. It's here because it has what the flat
shapes don't: gradual shading, texture and faint edges.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

import imgkit as ik

ROOT = Path(__file__).resolve().parents[1]
BALLS = [((-1.55, 1.0, 0.3), 1.0, (0.86, 0.26, 0.2), 0.12), ((0.75, 0.72, -0.55), 0.72, (0.16, 0.46, 0.82), 0.3),
         ((1.95, 1.15, 1.7), 1.15, (0.95, 0.74, 0.22), 0.1), ((-0.35, 0.36, -1.75), 0.36, (0.2, 0.62, 0.36), 0.2)]
LIGHT = np.array([-4.5, 6.5, -4.0])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _hit(origin: np.ndarray, ray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest thing along each ray, and which thing it is (-1 sky, 0 floor, 1.. balls)."""
    far = np.full(ray.shape[0], np.inf)
    what = np.full(ray.shape[0], -1)
    down = ray[:, 1] < -1e-6
    t = np.where(down, -origin[:, 1] / np.where(down, ray[:, 1], 1), np.inf)
    near = t > 1e-4
    far[near], what[near] = t[near], np.where(np.isfinite(t[near]), 0, -1)
    for i, (centre, radius, *_rest) in enumerate(BALLS, start=1):
        away = origin - np.array(centre)
        b = (away * ray).sum(1)
        disc = b * b - ((away * away).sum(1) - radius * radius)
        t = -b - np.sqrt(np.maximum(disc, 0))
        closer = (disc > 0) & (t > 1e-4) & (t < far)
        far[closer], what[closer] = t[closer], i
    return far, what


def _colour(origin: np.ndarray, ray: np.ndarray, rng: np.random.Generator, depth: int = 0) -> np.ndarray:
    far, what = _hit(origin, ray)
    up = np.clip(ray[:, 1:2], 0, 1)
    out = (1 - up) * np.array([0.9, 0.87, 0.84]) + up * np.array([0.42, 0.56, 0.78])
    seen = what >= 0
    if not seen.any():
        return out
    point = origin[seen] + ray[seen] * far[seen, None]
    kind = what[seen]
    normal = np.tile([0.0, 1.0, 0.0], (len(point), 1))
    tiles = ((np.floor(point[:, 0] * 1.15) + np.floor(point[:, 2] * 1.15)) % 2)[:, None]
    paint = np.where(tiles > 0, 0.83, 0.3) * np.array([1.0, 0.98, 0.95])
    shine = np.full(len(point), 0.14)
    for i, (centre, radius, colour, mirror) in enumerate(BALLS, start=1):
        here = kind == i
        normal[here] = (point[here] - np.array(centre)) / radius
        paint[here], shine[here] = colour, mirror
    lit = np.zeros(len(point))
    for _ in range(12 if depth == 0 else 2):
        lamp = LIGHT + rng.normal(0, 0.45, (len(point), 3))
        to_lamp = _unit(lamp - point)
        blocked = _hit(point + normal * 1e-3, to_lamp)[1] > 0
        lit += np.where(blocked, 0, np.clip((normal * to_lamp).sum(1), 0, 1))
    lit /= 12 if depth == 0 else 2
    shade = paint * (0.24 + 0.84 * lit)[:, None]
    bounce = ray[seen] - 2 * (ray[seen] * normal).sum(1, keepdims=True) * normal
    glint = np.clip((bounce * _unit(LIGHT - point)).sum(1), 0, 1) ** 60 * (kind > 0) * lit
    if depth < 2:
        shade = shade * (1 - shine[:, None]) + _colour(point + normal * 1e-3, bounce, rng, depth + 1) * shine[:, None]
    fog = np.clip((far[seen] - 6) / 26, 0, 1)[:, None]
    out[seen] = (shade + glint[:, None] * 0.7) * (1 - fog) + out[seen] * fog
    return out


def still_life(width: int = 480, height: int = 320, samples: int = 9) -> np.ndarray:
    rng = np.random.default_rng(20260918)
    eye = np.array([0.1, 1.9, -6.2])
    total = np.zeros((height * width, 3))
    for _ in range(samples):
        y, x = np.mgrid[0:height, 0:width] + rng.random((2, height, width))
        ray = np.stack([(x - width / 2) / height * 0.96, (height * 0.44 - y) / height * 0.96, np.ones_like(x)], axis=-1)
        ray = _unit(ray.reshape(-1, 3))
        total += _colour(np.tile(eye, (height * width, 1)), ray, rng)
    return np.clip(total / samples, 0, 1).reshape(height, width, 3) ** (1 / 1.25) * 255


def main() -> None:
    target = ROOT / "docs" / "data"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("shapes.png", "shapes-noisy.png", "low-contrast.png"):
        shutil.copyfile(ROOT / "data" / name, target / name)
    ik.write(still_life(), target / "still-life.png")

    crop = ik.read(target / "still-life.png")[150:186, 60:108]
    noisy = ik.read(target / "shapes-noisy.png")[120:156, 20:68]
    grey = ik.to_grayscale(crop)
    size, turn = ik.gradients(ik.blur(grey, 1.4))
    ridge = ik.non_maximum_suppression(size, turn)
    results = {
        "gray": grey, "blur": ik.blur(crop, 2.0), "wide": ik.blur(crop, 6.0), "median": ik.median_filter(noisy, 3), "median5": ik.median_filter(noisy, 5),
        "sharpen": ik.sharpen_image(crop, 1.4), "emboss": ik.correlate(crop, ik.emboss()), "sobelFlipped": ik.convolve(crop, ik.sobel_x()),
        "size": size, "turn": turn, "ridge": ridge, "edges": ik.edges(crop, 1.4, 0.1, 0.25), "equalise": ik.equalise(grey), "threshold": ik.threshold(grey),
        **{f"pad-{mode}": ik.correlate(crop, ik.box(5), mode) for mode in ("reflect", "edge", "constant", "wrap")},
    }
    expected = {
        "crop": crop.astype(int).ravel().tolist(), "noisy": noisy.astype(int).ravel().tolist(), "shape": [48, 36],
        "otsu": [ik.otsu_threshold(grey), ik.otsu_threshold(ik.to_grayscale(noisy)), ik.otsu_threshold(np.tile(np.arange(256.0), (4, 1)))],
        "results": {k: [round(float(x), 6) for x in v.ravel()[::7]] for k, v in results.items()},
    }
    out = ROOT / "tests" / "web" / "expected.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(expected) + "\n", encoding="utf-8")
    print(f"wrote 4 pictures to {target.relative_to(ROOT)} and {out.relative_to(ROOT)} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
