"""Locate the "ALTO EM" warning panels on the front photo without a trained
model: the panel's fixed design, found with thresholds and contours.

The panel is a black frame around a white "ALTO EM" cell (magnifier and
black letters) and a black block with the nutrients in white letters,
printed with a white outline around the frame. Two components give its box:

    white outline   on colored or dark packaging, the outline and the
                    white cell are one white component around the panel,
                    with the frame and the nutrient block dark inside
    black frame     on light packaging, the outline merges with the
                    background, but the frame and the nutrient block are
                    one dark component, with the cell and letters white

When the outline or the frame is broken, the white cell and the dark block
come out as two components: a white and a dark candidate side by side, of
about the same width (stacked) or height (side by side), are merged into
one.

A candidate is a component of either kind whose convex hull is close to a
rectangle (of any rotation) of panel size and shape, with a panel's share
of the other tone inside, and letters inside: components of the other tone
of letter size. Brightness is stretched to the photo's range and
thresholded at several levels, for dark and bright photos. The OCR of each
candidate's crop decides (warnings.find_warnings_in_panels, with the
panel-word purity rule), so a few false candidates per photo only cost OCR
calls. Tuned on the dev panel boxes (share of the labeled panels inside a
candidate's crop).
"""

import cv2
import numpy as np

from vision.common.detector import Box

# Long side the photo is located at.
SIDE = 1200
# Brightness stretched so these percentiles span 0-255. White: saturation
# below SAT and value above each of BRIGHT; dark: value below DARK_RATIO
# times that threshold.
STRETCH = (1, 99)
SAT = 90
BRIGHT = (110, 140, 170, 200, 230)
DARK_RATIO = 0.5
# Panel box: share of the photo; long / short side of its rotated
# rectangle (horizontal panels with three nutrients reach ~8); its convex
# hull's area over that rectangle's (a broken outline or perspective still
# leave a near-rectangular hull).
AREA = (0.001, 0.08)
ASPECT = 9.0
HULL_RECT = 0.7
# Share of the other tone inside the box.
OTHER = (0.12, 0.85)
# Letters: components of the other tone inside the box, not touching its
# border, with a height of LETTER of the box's short side. A candidate
# needs MIN_LETTERS; more letters rank it higher (up to 10).
LETTER = (0.04, 0.5)
MIN_LETTERS = 5
# Merging a white and a dark candidate: gap at most MERGE_GAP of the
# smallest side, overlapping along the shared side at least MERGE_ALIGN of
# the shorter one.
MERGE_GAP = 0.2
MERGE_ALIGN = 0.6
# Candidates kept per photo, best first (each costs an OCR call).
KEEP = 2
NMS_IOU = 0.5


def iou(a, b):
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    return inter / (a.w * a.h + b.w * b.h - inter) if inter else 0.0


def letters(other, x, y, w, h):
    """Components of the `other` tone inside the box of letter size."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        other[y : y + h, x : x + w], connectivity=8
    )
    cx, cy, cw, ch = stats[1:, 0], stats[1:, 1], stats[1:, 2], stats[1:, 3]
    side = min(w, h)
    inside = (cx > 0) & (cy > 0) & (cx + cw < w) & (cy + ch < h)
    sized = (ch >= LETTER[0] * side) & (ch <= LETTER[1] * side) & (cw <= 0.6 * w)
    return int((inside & sized).sum())


def shapes(mask, other, area):
    """Boxes of the components of `mask` shaped like a panel, with the
    `other` tone inside in a panel's share and as letters; score: hull
    rectangularity plus 0.1 per letter (up to 10)."""
    found = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not AREA[0] * area <= w * h <= AREA[1] * area:
            continue
        hull = cv2.convexHull(contour)
        _, (rw, rh), _ = cv2.minAreaRect(hull)
        if min(rw, rh) == 0 or max(rw, rh) / min(rw, rh) > ASPECT:
            continue
        rectangularity = cv2.contourArea(hull) / (rw * rh)
        if rectangularity < HULL_RECT:
            continue
        share = other[y : y + h, x : x + w].mean()
        if not OTHER[0] <= share <= OTHER[1]:
            continue
        count = letters(other, x, y, w, h)
        if count < MIN_LETTERS:
            continue
        found.append(Box(x, y, w, h, float(rectangularity + 0.1 * min(count, 10))))
    return found


def merged(whites, darks, area):
    """A white and a dark candidate side by side, as one box."""
    found = []
    for a in whites:
        for b in darks:
            gap_x = max(a.x, b.x) - min(a.x + a.w, b.x + b.w)
            gap_y = max(a.y, b.y) - min(a.y + a.h, b.y + b.h)
            reach = MERGE_GAP * min(a.w, a.h, b.w, b.h)
            stacked = gap_y <= reach and -gap_x >= MERGE_ALIGN * min(a.w, b.w)
            beside = gap_x <= reach and -gap_y >= MERGE_ALIGN * min(a.h, b.h)
            if not (stacked or beside):
                continue
            x0, y0 = min(a.x, b.x), min(a.y, b.y)
            x1, y1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
            if (x1 - x0) * (y1 - y0) > AREA[1] * area:
                continue
            score = (a.score + b.score) / 2 + 0.05
            found.append(Box(x0, y0, x1 - x0, y1 - y0, score))
    return found


def locate_panels(image, keep=KEEP) -> list[Box]:
    """Panel candidates in photo pixels, best first."""
    height, width = image.shape[:2]
    scale = SIDE / max(height, width)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[..., 1], hsv[..., 2].astype(np.float32)
    low, high = np.percentile(value, STRETCH)
    value = np.clip((value - low) * 255 / max(high - low, 1), 0, 255)
    whites, darks = [], []
    for bright in BRIGHT:
        white = ((value > bright) & (saturation < SAT)).astype(np.uint8)
        dark = (value < bright * DARK_RATIO).astype(np.uint8)
        whites += shapes(white, dark, value.size)
        darks += shapes(dark, white, value.size)
    found = whites + darks + merged(whites, darks, value.size)
    found.sort(key=lambda box: -box.score)
    kept = []
    for box in found:
        if all(iou(box, k) < NMS_IOU for k in kept):
            kept.append(box)
    return [
        Box(
            int(b.x / scale),
            int(b.y / scale),
            max(1, int(b.w / scale)),
            max(1, int(b.h / scale)),
            b.score,
        )
        for b in kept[:keep]
    ]
