"""Before/after overlay: old Canny-stroke measurement (from git HEAD) vs new radial one.

Green = manual CVAT ellipse, blue = old measurement, red = new measurement.
Writes per-spore crops and one grid to analysis_output/before_after/.
"""

import importlib.util
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

import bees.morphology as new_morph

_old_src = subprocess.run(
    ["git", "show", "HEAD~1:bees/morphology.py"],
    capture_output=True, text=True, cwd=_REPO_ROOT, check=True,
).stdout
_tmp = Path(tempfile.gettempdir()) / "morphology_old.py"
_tmp.write_text(_old_src, encoding="utf-8")
_spec = importlib.util.spec_from_file_location("morphology_old", _tmp)
old_morph = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old_morph)

DATA = _REPO_ROOT / "dataset_train" / "bees_dataset#3_2025-08-22"
OUT = _REPO_ROOT / "analysis_output" / "before_after"
OUT.mkdir(parents=True, exist_ok=True)

COMMON = dict(
    confidence=0.7, padding_ratio=0.15, montage_columns=10,
    microns_per_pixel=None, analysis_square_size=0,
)
settings_new = new_morph.MorphologySettings(estimator="radial_rim", estimators={}, **COMMON)
settings_old = old_morph.MorphologySettings(canny_threshold1=40, canny_threshold2=120, **COMMON)

SCALE = 10
LABEL_H = 46


def ellipse_bbox(cx, cy, rx, ry, rotation, margin=2.0):
    t = math.radians(rotation)
    ex = math.sqrt((rx * math.cos(t)) ** 2 + (ry * math.sin(t)) ** 2)
    ey = math.sqrt((rx * math.sin(t)) ** 2 + (ry * math.cos(t)) ** 2)
    return (cx - ex - margin, cy - ey - margin, cx + ex + margin, cy + ey + margin)


def draw_ellipse(vis, cx, cy, a, b, angle, origin, color):
    cv2.ellipse(
        vis,
        (int(round(cx - origin[0])), int(round(cy - origin[1]))),
        (max(1, int(round(a / 2))), max(1, int(round(b / 2)))),
        angle, 0, 360, color, 1,
    )


def main():
    root = ET.parse(DATA / "annotations.xml").getroot()
    tiles = []
    per_image = {}
    for image_elem in root.iter("image"):
        name = image_elem.get("name")
        path = DATA / name
        if not path.exists():
            continue
        for e in image_elem.iter("ellipse"):
            per_image.setdefault(name, []).append(e)
    picked = []
    for name, ellipses in sorted(per_image.items()):
        ellipses.sort(key=lambda e: -(float(e.get("rx")) * float(e.get("ry"))))
        picked.append((name, ellipses[len(ellipses) // 2]))
        if len(picked) >= 8:
            break

    for name, e in picked:
        cx, cy = float(e.get("cx")), float(e.get("cy"))
        rx, ry = float(e.get("rx")), float(e.get("ry"))
        rot = float(e.get("rotation", "0"))
        image = Image.open(DATA / name)
        bbox = ellipse_bbox(cx, cy, rx, ry, rot)
        det = {"bbox": bbox, "confidence": 0.95, "class_name": "spore"}
        old = old_morph.measure_detections(
            image, [det], settings_old, image_path=name, class_names=["spore"]
        )[0]
        new = new_morph.measure_detections(
            image, [det], settings_new, image_path=name, class_names=["spore"]
        )[0]

        x1 = max(0, int(math.floor(bbox[0])) - 6)
        y1 = max(0, int(math.floor(bbox[1])) - 6)
        x2 = min(image.width, int(math.ceil(bbox[2])) + 6)
        y2 = min(image.height, int(math.ceil(bbox[3])) + 6)
        vis = cv2.cvtColor(np.array(image.crop((x1, y1, x2, y2)).convert("RGB")), cv2.COLOR_RGB2BGR)
        origin = (x1, y1)
        draw_ellipse(vis, cx, cy, 2 * rx, 2 * ry, rot, origin, (0, 200, 0))
        draw_ellipse(vis, old.center_x, old.center_y, old.major_px, old.minor_px, old.angle_deg, origin, (255, 0, 0))
        draw_ellipse(vis, new.center_x, new.center_y, new.major_px, new.minor_px, new.angle_deg, origin, (0, 0, 255))

        big = cv2.resize(vis, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        tile = np.full((big.shape[0] + LABEL_H, big.shape[1], 3), 255, np.uint8)
        tile[: big.shape[0]] = big
        cv2.putText(tile, f"old {old.major_px:.1f}x{old.minor_px:.1f}",
                    (2, big.shape[0] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(tile, f"new {new.major_px:.1f}x{new.minor_px:.1f}",
                    (2, big.shape[0] + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, f"ref {2*max(rx,ry):.1f}x{2*min(rx,ry):.1f}",
                    (2, big.shape[0] + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 150, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
        cv2.imwrite(str(OUT / f"{Path(name).stem}_{len(tiles)}.png"), tile)

    width = max(t.shape[1] for t in tiles)
    cols = 4
    rows = math.ceil(len(tiles) / cols)
    height = max(t.shape[0] for t in tiles)
    grid = np.full((rows * height + (rows + 1) * 4, cols * width + (cols + 1) * 4, 3), 200, np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = 4 + r * (height + 4), 4 + c * (width + 4)
        grid[y: y + tile.shape[0], x: x + tile.shape[1]] = tile
    cv2.imwrite(str(OUT / "grid.png"), grid)
    print("saved", len(tiles), "tiles + grid to", OUT)


if __name__ == "__main__":
    main()
