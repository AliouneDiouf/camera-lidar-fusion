"""Step 1: puts the lidar points on the camera image, then gives each detected object a distance.

Camera: what is it?      Lidar: how far is it?      Together: a car at 20 m.

Run: python first_look.py kitti 0005 40      (folder, drive, image)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
FAR = 60      # meters, for the colors


def read_calibration(path):
    """The three matrices measured once by KITTI, valid as long as nobody touches the sensors."""
    c = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            name, values = line.split(":")
            c[name] = np.array(values.split(), float)
    P = c["P2"].reshape(3, 4)                                         # camera: meters -> pixels
    R, T = np.eye(4), np.eye(4)
    R[:3, :3] = c["R0_rect"].reshape(3, 3)                            # small rotation that straightens the images
    T[:3] = c["Tr_velo_to_cam"].reshape(3, 4)                         # lidar position -> camera position
    return P, R @ T


def project(points, P, T, shape):
    """Lidar points (x forward, y left, z up, in meters) -> pixels and distances."""
    ahead = points[points[:, 0] > 1, :3]                              # a camera does not see behind itself
    seen = T @ np.c_[ahead, np.ones(len(ahead))].T                    # 1. change of viewpoint: lidar -> camera
    u, v, depth = P @ seen                                            # 2. the lens: camera -> image
    u, v = u / depth, v / depth                                       # 3. far things look small: divide by the distance
    inside = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return np.c_[u, v][inside], depth[inside]


def distance(box, pixels, depth):
    """Distance of an object: the points in the middle of its box, without the background."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x, y = pixels.T
    d = np.sort(depth[(x > x1 + .2 * w) & (x < x2 - .2 * w) & (y > y1 + .2 * h) & (y < y2 - .2 * h)])
    if len(d) < 3:
        return None
    # The box also holds points of the wall behind: keep the largest group of points at the same distance
    groups = np.split(d, np.where(np.diff(d) > 1)[0] + 1)
    return np.median(max(groups, key=len))


def color(d):
    return cv2.applyColorMap(np.uint8([[255 * (1 - min(d, FAR) / FAR)]]), cv2.COLORMAP_TURBO)[0, 0].tolist()


def top_view(points, size, meters=50):
    """The lidar alone, seen from above. The car is at the bottom, in the middle."""
    img = np.full((size[1], size[0], 3), 18, np.uint8)
    scale = size[1] / meters
    for x, y, z in points[(points[:, 0] > 0) & (points[:, 0] < meters) & (points[:, 2] > -1.4), :3]:
        cv2.circle(img, (int(size[0] / 2 - y * scale), int(size[1] - x * scale)), 1, color(x), -1)
    for m in range(10, meters, 10):
        cv2.circle(img, (size[0] // 2, size[1]), int(m * scale), (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(img, f"{m} m", (size[0] // 2 + 6, int(size[1] - m * scale) - 5), 0, .5, (210, 210, 210), 1, cv2.LINE_AA)
    return img


def main():
    from kitti import Sequence
    folder, drive, number = sys.argv[1], sys.argv[2], int(sys.argv[3])
    s = Sequence(folder, drive)
    image, points = s.image(number), s.points(number)
    pixels, depth = project(points, s.P, s.T, image.shape)
    print(f"{len(points)} lidar points, {len(pixels)} visible in the image")

    from ultralytics import YOLO
    boxes = YOLO("yolo11m.pt")(image, classes=list(NAMES), imgsz=1280, conf=.4, verbose=False)[0].boxes
    overlay, fused = image.copy(), image.copy()
    for (x, y), d in zip(pixels.astype(int), depth):
        cv2.circle(overlay, (int(x), int(y)), 2, color(d), -1)
    for box, c in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)):
        d = distance(box, pixels, depth)
        text = f"{NAMES[c]} {d:.1f} m" if d else f"{NAMES[c]} ?"
        print(" ", text)
        x1, y1, x2, y2 = box.astype(int)
        k = color(d) if d else (200, 200, 200)
        cv2.rectangle(fused, (x1, y1), (x2, y2), k, 2)
        w = cv2.getTextSize(text, 0, .6, 2)[0][0]
        cv2.rectangle(fused, (x1, y1 - 22), (x1 + w + 8, y1), k, -1)
        cv2.putText(fused, text, (x1 + 4, y1 - 6), 0, .6, (0, 0, 0), 2, cv2.LINE_AA)
    out = f"first_look_{drive}_{number}.png"
    cv2.imwrite(out, np.vstack([image, top_view(points, (image.shape[1], 620)), overlay, fused]))
    print("Saved:", out)


if __name__ == "__main__":
    main()
