import cv2
import numpy as np
import pytest

from vision.front.locate import locate_panels

RED, WHITE, BLACK = (40, 40, 200), (255, 255, 255), (0, 0, 0)


def panel(image, x, y, w, h):
    """An "ALTO EM" panel: white outline, black frame, white cell on top
    (magnifier and letters in black), black nutrient block below (white
    letters)."""
    cv2.rectangle(image, (x, y), (x + w, y + h), WHITE, -1)
    o = max(2, w // 30)
    cv2.rectangle(image, (x + o, y + o), (x + w - o, y + h - o), BLACK, -1)
    f = 2 * o
    cell = (y + f, y + int(0.4 * h))
    cv2.rectangle(image, (x + f, cell[0]), (x + w - f, cell[1]), WHITE, -1)
    cv2.circle(image, (x + w // 5, (cell[0] + cell[1]) // 2), h // 12, BLACK, 2)
    cv2.putText(
        image,
        "ALTO EM",
        (x + w // 3, cell[1] - h // 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        w / 300,
        BLACK,
        2,
    )
    for i, word in enumerate(("ACUCAR", "ADICIONADO")):
        cv2.putText(
            image,
            word,
            (x + w // 8, y + int((0.6 + 0.2 * i) * h)),
            cv2.FONT_HERSHEY_SIMPLEX,
            w / 330,
            WHITE,
            2,
        )


@pytest.mark.parametrize("background", [RED, WHITE], ids=["colored", "light"])
def test_locates_the_panel_on_colored_and_light_packaging(background):
    image = np.full((1600, 1200, 3), background, np.uint8)
    panel(image, 700, 300, 240, 220)
    boxes = locate_panels(image)
    assert boxes
    best = max(
        boxes,
        key=lambda b: max(0, min(b.x + b.w, 940) - max(b.x, 700))
        * max(0, min(b.y + b.h, 520) - max(b.y, 300)),
    )
    assert abs(best.x - 700) < 20 and abs(best.y - 300) < 20
    assert abs(best.w - 240) < 30 and abs(best.h - 220) < 30


def test_nothing_on_a_plain_photo():
    assert locate_panels(np.full((1600, 1200, 3), RED, np.uint8)) == []
