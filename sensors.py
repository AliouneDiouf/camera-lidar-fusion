"""What each sensor measures, separately.

Camera: a kind of object, a precise direction, a rough distance.
Lidar:  groups of points with a precise position, but no name.
"""
from pathlib import Path

import cv2
import numpy as np

HEIGHT = {"person": 1.7, "cyclist": 1.75, "vehicle": 1.6}      # typical heights, to guess a distance from an image
VEHICLES = (2, 5, 7)


def detect(sequence, model="yolo11m.pt"):
    """YOLO on the whole sequence, kept in a file. Rows: image, x1, y1, x2, y2, score, class."""
    cache = sequence.folder / f"{Path(model).stem}.npz"
    if cache.exists():
        return np.load(cache)["d"]
    from ultralytics import YOLO
    model, rows = YOLO(model), []
    for k in range(len(sequence)):
        r = model(sequence.image(k), classes=[0, 1, 2, 5, 7], conf=.3, imgsz=1280, verbose=False)[0]
        rows += [[k, *b] for b in r.boxes.data.cpu().numpy()]
        print(f"\rYOLO {k + 1}/{len(sequence)}", end="", flush=True)
    print()
    np.savez_compressed(cache, d=np.array(rows).reshape(-1, 7))
    return np.load(cache)["d"]


def overlap(a, b):
    """Part of the smaller box covered by the other one."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def camera(rows, sequence):
    """YOLO boxes -> list of dict(kind, box, score, angle, distance). A person on a bicycle becomes a cyclist."""
    people = [r for r in rows if r[5] == 0]
    bikes = [r for r in rows if r[5] == 1]
    objects = []
    for r in people:
        ridden = [b for b in bikes if overlap(r, b) > .3 and b[3] > r[3] - .1 * (r[3] - r[1])
                  and abs(b[0] + b[2] - r[0] - r[2]) < r[2] - r[0]]
        box = r[:4].copy()
        for b in ridden:
            box = np.r_[np.minimum(box[:2], b[:2]), np.maximum(box[2:], b[2:4])]
        objects.append(("cyclist" if ridden else "person", box, r[4]))
    cars = sorted((r for r in rows if r[5] in VEHICLES), key=lambda r: -r[4])
    for i, r in enumerate(cars):      # the same van can be seen as a car and as a truck
        if all(overlap(r, q) < .8 for q in cars[:i]):
            objects.append(("vehicle", r[:4], r[4]))
    out, P, backwards = [], sequence.P, np.linalg.inv(sequence.T[:3, :3])
    for kind, box, s in objects:
        ray = backwards @ [((box[0] + box[2]) / 2 - P[0, 2]) / P[0, 0], 0, 1]      # direction, in the lidar axes
        cut = box[0] < 5 or box[2] > 1237 or box[3] > 372                          # partly outside the image
        out.append(dict(kind=kind, box=box, score=s, cut=cut, angle=np.arctan2(ray[1], ray[0]),
                        distance=P[1, 1] * HEIGHT[kind] / (box[3] - box[1])))
    return out


def lidar(points, cell=.2):
    """Points -> groups, each one an array of (x, y). The ground is removed, then touching points are gathered."""
    x, y, z = points[:, :3].T
    p = points[(x > 1) & (x < 55) & (np.abs(y) < x + 1) & (z > -1.35) & (z < .6), :2]
    grid = np.zeros((280, 600), np.uint8)
    i, j = (p[:, 0] / cell).astype(int), ((p[:, 1] + 60) / cell).astype(int)
    grid[i, j] = 1
    _, labels = cv2.connectedComponents(cv2.dilate(grid, np.ones((2, 2), np.uint8)))
    labels = labels[i, j]
    order = np.argsort(labels)
    groups = np.split(p[order], np.where(np.diff(labels[order]))[0] + 1)
    return [g for g in groups if len(g) >= 4 and np.ptp(g, axis=0).max() < 7]
