"""Compares the tracks with the true positions given by KITTI, with one sensor, with both, and during a failure.

Run: python evaluate.py kitti          (drive 0005, used to choose the settings)
     python evaluate.py kitti 0014     (another drive, never used to choose anything)
"""
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

import sensors
from fusion import SAME, Fusion, rotation
from kitti import Sequence


def run(s, boxes, groups, no_lidar=(), no_camera=()):
    """no_lidar, no_camera: images during which the sensor is off."""
    f, out = Fusion(s), []
    for k in range(len(s)):
        seen = None if k in no_camera else sensors.camera(boxes[boxes[:, 0] == k][:, 1:], s)
        tracks = f.update(k, seen, *((None, None) if k in no_lidar else groups[k]))
        out.append([(t.number, t.kind, *(rotation(s.poses[k, 2]).T @ (t.x[:2] - s.poses[k, :2]))) for t in tracks])
    return out


def score(s, out, frames=None, only=None, limit=3.):
    """Median and 95 % position error, share of objects followed, changes of number."""
    errors, total, last, switches = [], 0, {}, 0
    for k, (truth, found) in enumerate(zip(s.truth(), out)):
        truth = [t for t in truth if t[4] and 3 < t[2] < 40 and abs(t[3]) < .75 * t[2] and (not only or t[1] == only)]
        if frames is not None and k not in frames:
            continue
        total += len(truth)
        if not truth or not found:
            continue
        c = np.array([[np.hypot(t[2] - f[2], t[3] - f[3]) if f[1] in SAME[t[1]] else 99 for f in found] for t in truth])
        for i, j in zip(*linear_sum_assignment(np.minimum(c, limit + 1))):
            if c[i, j] < limit:
                errors.append(c[i, j])
                switches += last.get(truth[i][0], found[j][0]) != found[j][0]
                last[truth[i][0]] = found[j][0]
    if not errors:
        return np.nan, np.nan, 0, switches
    e = np.array(errors)
    return np.median(e), np.percentile(e, 95), 100 * len(e) / total, switches


def main():
    s = Sequence(*(sys.argv[1:] or ["kitti"]))
    boxes = sensors.detect(s)
    groups = [(sensors.lidar(p), p) for p in map(s.points, range(len(s)))]
    header = f"{'':18}{'median error':>14}{'95 % below':>13}{'followed':>10}{'switches':>10}"
    print(f"\nWhole sequence\n{header}")
    for name, off in (("Camera only", range(len(s))), ("Camera + lidar", ())):
        a, b, c, d = score(s, run(s, boxes, groups, no_lidar=off))
        print(f"{name:18}{a:12.2f} m{b:11.2f} m{c:8.0f} %{d:10}")

    # Failures: only on objects that the drive really contains, at 6 different moments
    cuts = [range(int(k), int(k) + 20) for k in np.linspace(.2 * len(s), .85 * len(s), 6)]
    only = "cyclist" if "_0005_" in s.folder.name else None
    cuts = [range(k, k + 20) for k in range(30, 131, 20)] if only else cuts
    print(f"\n{'The cyclist' if only else 'All objects'} during a failure of 2 seconds (mean of 6 failures)\n{header}")
    for name, lidar_off, camera_off in (("No failure", 0, 0), ("Lidar off", 1, 0), ("Camera off", 0, 1), ("Both off", 1, 1)):
        a, b, c, d = np.nanmean([score(s, run(s, boxes, groups, cut if lidar_off else (), cut if camera_off else ()),
                                    cut, only) for cut in cuts], axis=0)
        print(f"{name:18}{a:12.2f} m{b:11.2f} m{c:8.0f} %{d:10.1f}")


if __name__ == "__main__":
    main()
