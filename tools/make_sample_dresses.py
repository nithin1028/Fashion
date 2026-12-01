"""Create three flat-lay sample garments so the try-on app works immediately."""

from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "dresses"
OUT.mkdir(parents=True, exist_ok=True)


def blank(width=400, height=520):
    return np.zeros((height, width, 4), np.uint8), np.zeros((height, width), np.uint8)


def save(name, image, mask):
    image[:, :, 3] = mask
    cv2.imwrite(str(OUT / name), image)
    print(f"wrote {OUT / name}")


def folds(image, mask, strength=18):
    height, width = mask.shape
    x = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    shade = (1 - np.abs(x) * 0.35 - 0.12 * np.linspace(0, 1, height)[:, None] ** 2)
    image[:, :, :3] = np.clip(
        image[:, :, :3].astype(np.float32) * shade[:, :, None], 0, 255
    ).astype(np.uint8)


def make_tshirt():
    image, mask = blank()
    colour = (225, 130, 55)
    cv2.fillPoly(mask, [np.array([[125, 85], [275, 85], [295, 420], [105, 420]])], 255)
    cv2.fillPoly(mask, [np.array([[125, 85], [58, 145], [100, 215], [135, 155]])], 255)
    cv2.fillPoly(mask, [np.array([[275, 85], [342, 145], [300, 215], [265, 155]])], 255)
    cv2.ellipse(mask, (200, 78), (42, 22), 0, 0, 360, 0, -1)
    image[:, :, :3][mask > 0] = colour
    cv2.rectangle(image, (105, 300), (295, 315), (245, 180, 120), -1)
    folds(image, mask)
    save("tshirt.png", image, mask)


def make_shirt():
    image, mask = blank()
    colour = (210, 210, 205)
    cv2.fillPoly(mask, [np.array([[135, 80], [265, 80], [285, 455], [115, 455]])], 255)
    cv2.fillPoly(mask, [np.array([[135, 80], [45, 150], [80, 320], [140, 165]])], 255)
    cv2.fillPoly(mask, [np.array([[265, 80], [355, 150], [320, 320], [260, 165]])], 255)
    cv2.fillPoly(mask, [np.array([[170, 80], [200, 135], [230, 80]])], 0)
    image[:, :, :3][mask > 0] = colour
    for y in range(140, 450, 55):
        cv2.circle(image, (200, y), 6, (90, 90, 90), -1)
    folds(image, mask, 12)
    save("shirt.png", image, mask)


def make_gown():
    image, mask = blank()
    colour = (175, 85, 165)
    cv2.fillPoly(
        mask,
        [np.array([[135, 75], [265, 75], [275, 250], [365, 500], [35, 500], [125, 250]])],
        255,
    )
    cv2.ellipse(mask, (200, 70), (38, 18), 0, 0, 360, 0, -1)
    image[:, :, :3][mask > 0] = colour
    for x in range(70, 340, 28):
        cv2.line(image, (x, 260), (x + (x - 200) // 4, 495), (120, 55, 115), 3)
    folds(image, mask, 22)
    save("gown.png", image, mask)


if __name__ == "__main__":
    make_tshirt()
    make_shirt()
    make_gown()
