"""Draw detections onto an image for the annotated-output asset."""

import cv2
import numpy as np
from numpy.typing import NDArray

from dryads.runners.vision.infer import Detection

# Fixed BGR palette, cycled by class id. Chosen to stay apart in hue *and*
# lightness so overlays remain tellable on dark forest and bright bare-earth
# imagery alike (the frontend uses matching colours plus labels; see §6.3).
_PALETTE: list[tuple[int, int, int]] = [
    (80, 120, 255),  # warm red-orange
    (255, 200, 60),  # cyan-blue
    (90, 220, 120),  # green
    (200, 120, 255),  # magenta
    (60, 230, 240),  # yellow
    (255, 140, 160),  # violet-blue
]


def draw_detections(
    image_bgr: NDArray[np.uint8],
    detections: list[Detection],
    min_confidence: float = 0.0,
) -> NDArray[np.uint8]:
    out = image_bgr.copy()
    thickness = max(1, round(min(out.shape[:2]) / 400))
    for det in detections:
        if det.confidence < min_confidence:
            continue
        color = _PALETTE[det.class_id % len(_PALETTE)]
        p1 = (round(det.x1), round(det.y1))
        p2 = (round(det.x2), round(det.y2))
        cv2.rectangle(out, p1, p2, color, thickness)
        label = f"{det.class_name} {det.confidence:.2f}"
        font_scale = thickness / 3
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = max(p1[1] - th - baseline, 0)
        cv2.rectangle(out, (p1[0], top), (p1[0] + tw, top + th + baseline), color, -1)
        cv2.putText(
            out,
            label,
            (p1[0], top + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return out


def encode_jpeg(image_bgr: NDArray[np.uint8], quality: int = 85) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("failed to encode annotated image as JPEG")
    return bytes(buffer.tobytes())
