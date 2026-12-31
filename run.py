"""Makes the video: the camera above, the view from the top below.

Run: python run.py kitti
     python run.py kitti --drive 0014
     python run.py kitti --lidar-off 60 80      (the lidar fails from image 60 to image 80)
"""
import argparse
from collections import defaultdict, deque

import cv2
import numpy as np

import sensors
from fusion import Fusion, rotation
from kitti import Sequence

COLORS = {"person": (90, 200, 255), "cyclist": (255, 190, 40), "vehicle": (120, 230, 120)}      # blue, green, red
W, H, METERS = 1242, 640, 42
SCALE = H / METERS
RED, WHITE, GREY = (70, 80, 250), (240, 240, 240), (130, 130, 130)


def text(img, s, x, y, color=WHITE, size=.55, bold=1):
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA)


def spot(p):
    """Position relative to our car, in meters -> pixel of the top view."""
    return int(W / 2 - p[1] * SCALE), int(H - 12 - p[0] * SCALE)


def top_view(points, tracks, trails, pose, lidar_on, camera_on):
    img = np.full((H, W, 3), 20, np.uint8)
    for m in range(10, METERS, 10):
        cv2.circle(img, spot((0, 0)), int(m * SCALE), (62, 62, 62), 1, cv2.LINE_AA)
        text(img, f"{m} m", W / 2 + 5, H - 16 - m * SCALE, GREY, .45)
    if points is not None:
        p = points[(points[:, 0] > 0) & (points[:, 0] < METERS) & (points[:, 2] > -1.35)]
        u, v = (W / 2 - p[:, 1] * SCALE).astype(int), (H - 12 - p[:, 0] * SCALE).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        img[v[ok], u[ok]] = (150, 150, 150)
    back = rotation(pose[2]).T
    for t in tracks:
        c = COLORS[t.kind]
        line = [spot(back @ (q - pose[:2])) for q in trails[t.number]]
        cv2.polylines(img, [np.array(line)], False, c, 2, cv2.LINE_AA)
        here = back @ (t.x[:2] - pose[:2])
        # The doubt of the filter: 95 % chance that the object is inside the ellipse
        values, axes = np.linalg.eigh(back @ t.P[:2, :2] @ back.T)
        big = axes[:, 1]
        cv2.ellipse(img, spot(here), tuple(int(max(3, 2.45 * np.sqrt(v) * SCALE)) for v in values[::-1]),
                    np.degrees(np.arctan2(-big[0], -big[1])), 0, 360, c, 2, cv2.LINE_AA)
        x, y = spot(here)
        cv2.circle(img, (x, y), 4, c, -1, cv2.LINE_AA)
        text(img, f"{t.kind} {t.number}", x + 14, y - 4, c, .5)
        text(img, f"{3.6 * np.hypot(*t.x[2:]):.0f} km/h", x + 14, y + 13, WHITE, .45)
    cv2.drawMarker(img, spot((0, 0)), WHITE, cv2.MARKER_TRIANGLE_UP, 18, 2)
    for i, (name, on) in enumerate((("Camera", camera_on), ("Lidar", lidar_on))):
        cv2.circle(img, (28, 32 + 32 * i), 8, (120, 230, 120) if on else RED, -1, cv2.LINE_AA)
        text(img, name if on else f"{name} OFF", 46, 38 + 32 * i, WHITE if on else RED, .65, 1 if on else 2)
    text(img, "Ellipse: doubt of the filter (95 %)", W - 300, H - 16, GREY, .5)
    return img


def draw(image, tracks, pose):
    for t in tracks:
        if t.box is None:
            continue
        x1, y1, x2, y2 = t.box.astype(int)
        c = COLORS[t.kind]
        label = f"{t.kind} {t.number}  {np.hypot(*(t.x[:2] - pose[:2])):.1f} m"
        cv2.rectangle(image, (x1, y1), (x2, y2), c, 2)
        w = cv2.getTextSize(label, 0, .5, 1)[0][0]
        cv2.rectangle(image, (x1, y1 - 19), (x1 + w + 8, y1), c, -1)
        text(image, label, x1 + 4, y1 - 5, (0, 0, 0), .5)
    return image


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder")
    a.add_argument("--drive", default="0005")
    a.add_argument("--lidar-off", nargs=2, type=int, default=(0, 0), metavar=("FROM", "TO"))
    a.add_argument("--camera-off", nargs=2, type=int, default=(0, 0), metavar=("FROM", "TO"))
    a.add_argument("--output", default="fusion.mp4")
    a = a.parse_args()
    s = Sequence(a.folder, a.drive)
    boxes, f = sensors.detect(s), Fusion(s)
    trails = defaultdict(lambda: deque(maxlen=60))
    video = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, 375 + H))
    for k in range(len(s)):
        lidar_on, camera_on = not a.lidar_off[0] <= k < a.lidar_off[1], not a.camera_off[0] <= k < a.camera_off[1]
        points = s.points(k) if lidar_on else None
        seen = sensors.camera(boxes[boxes[:, 0] == k][:, 1:], s) if camera_on else None
        tracks = f.update(k, seen, sensors.lidar(points) if lidar_on else None, points)
        for t in tracks:
            trails[t.number].append(t.x[:2].copy())
        image = s.image(k) if camera_on else np.zeros((375, W, 3), np.uint8)
        video.write(np.vstack([draw(image, tracks, s.poses[k]), top_view(points, tracks, trails, s.poses[k], lidar_on, camera_on)]))
        print(f"\rImage {k + 1}/{len(s)}", end="", flush=True)
    video.release()
    print(f"\nVideo saved: {a.output}")


if __name__ == "__main__":
    main()
