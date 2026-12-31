"""Reads a KITTI sequence: images, lidar points, position of our car, true position of the objects."""
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

from first_look import read_calibration

LIDAR_ON_CAR = np.array([0.81, -0.32])      # position of the lidar relative to the GPS, in meters
KINDS = {"Car": "vehicle", "Van": "vehicle", "Truck": "vehicle", "Pedestrian": "person", "Cyclist": "cyclist"}


def unzip(folder, drive):
    """Extracts the files of this drive that are needed: one camera, the lidar, the GPS and the true positions."""
    for path in list(Path(folder).glob(f"*drive_{drive}_sync.zip")) + list(Path(folder).glob(f"*drive_{drive}_tracklets.zip")):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                wanted = any(part in name for part in ("/image_02/", "/velodyne_points/", "/oxts/", "tracklet_labels"))
                if wanted and not name.endswith("/") and not (Path(folder) / name).exists():
                    z.extract(name, folder)


class Sequence:
    def __init__(self, folder, drive="0005"):
        unzip(folder, drive)
        found = sorted(Path(folder).rglob(f"*drive_{drive}_sync/image_02/data"))
        if not found:
            raise SystemExit(f"Drive {drive} not found in {folder}. Put its '_sync.zip' and '_tracklets.zip' files there.")
        self.folder = found[0].parents[1]
        self.images = sorted(found[0].glob("*.png"))
        self.P, self.T = read_calibration(Path(__file__).parent / "calibration.txt")
        self.poses = self.read_poses()

    def __len__(self):
        return len(self.images)

    def image(self, k):
        return cv2.imread(str(self.images[k]))

    def points(self, k):
        path = self.folder / "velodyne_points" / "data" / f"{self.images[k].stem}.bin"
        return np.fromfile(path, np.float32).reshape(-1, 4)

    def read_poses(self):
        """Position (x, y) and heading of the lidar in a frame fixed to the ground, from GPS and inertial unit."""
        rows = np.array([np.loadtxt(self.folder / "oxts" / "data" / f"{p.stem}.txt") for p in self.images])
        scale = np.cos(np.radians(rows[0, 0])) * 6378137
        x = scale * np.radians(rows[:, 1])
        y = scale * np.log(np.tan(np.pi / 4 + np.radians(rows[:, 0]) / 2))
        yaw = rows[:, 5]
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = x + c * LIDAR_ON_CAR[0] - s * LIDAR_ON_CAR[1], y + s * LIDAR_ON_CAR[0] + c * LIDAR_ON_CAR[1]
        return np.c_[x - x[0], y - y[0], yaw]

    def truth(self):
        """For each image: list of (number, kind, x, y, visible), x and y relative to the lidar."""
        out = [[] for _ in self.images]
        paths = list(self.folder.rglob("tracklet_labels.xml"))
        if not paths:
            raise SystemExit("tracklet_labels.xml not found: add the '_tracklets.zip' file.")
        for n, t in enumerate(ET.parse(paths[0]).getroot().find("tracklets").findall("item")):
            kind = KINDS.get(t.find("objectType").text)
            first = int(t.find("first_frame").text)
            for i, p in enumerate(t.find("poses").findall("item")):
                if kind and first + i < len(out):
                    seen = p.find("occlusion").text in ("0", "1") and p.find("truncation").text == "0"
                    out[first + i].append((n, kind, float(p.find("tx").text), float(p.find("ty").text), seen))
        return out
