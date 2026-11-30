"""Image helpers shared by the pipelines."""

import cv2

# Degrees to turn the photo clockwise so that it is upright (OSD's "rotate").
ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate(image, degrees):
    return cv2.rotate(image, ROTATIONS[degrees]) if degrees else image
