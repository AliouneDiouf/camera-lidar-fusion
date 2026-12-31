"""Tracks each object in meters, on the ground, with one Kalman filter corrected by two sensors.

State: [x, y, speed x, speed y] in a frame fixed to the ground. Our own car moves, the ground does not.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from first_look import distance, project

ACCELERATION = 2.0                    # m/s2, how much an object can surprise us
# Length and width that the lidar really touches. For a cyclist it is the rider: the thin wheels send little back
SIZE = {"person": (.6, .6), "cyclist": (.7, .6), "vehicle": (4.3, 1.8)}
LIDAR_ERROR = {"person": .15, "cyclist": .2, "vehicle": .35}                   # meters
CAMERA_ANGLE = np.radians(.7)
CAMERA_DISTANCE = {"person": .1, "cyclist": .1, "vehicle": .25}               # part of the distance. A van is taller than a car
GATE = 9.21                           # 99 % of the correct measurements fall below (two numbers, chi-square law)
LEARNED = .05                         # the same, once the lidar has taught the camera the size of this object
LIDAR_IN_BOX = 1.                     # meters, the box can also hold a part of something else
START_SPEED = 10                      # m/s, doubt on the speed of a new object: an oncoming car is fast
MIN_HITS, MAX_MISSES = 3, 10          # images
SAME = {"person": ("person", "cyclist"), "cyclist": ("person", "cyclist"), "vehicle": ("vehicle",)}   # often confused


def rotation(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


class Track:
    def __init__(self, number, kind, position, doubt):
        self.number, self.hits, self.misses, self.unnamed = number, 1, 0, 0
        self.votes, self.lidar_works = {kind: 1.}, True
        self.x = np.r_[position, 0, 0]
        self.P = np.diag([doubt, doubt, START_SPEED, START_SPEED]) ** 2.
        self.box, self.seen_by = None, ""
        self.size, self.lessons = 1., 0      # real size / typical size, learned while the lidar works

    @property
    def kind(self):
        """The name given most often by the camera, not just the first one."""
        return max(self.votes, key=self.votes.get)

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.vstack([np.eye(2) * dt ** 2 / 2, np.eye(2) * dt])
        self.x, self.P = F @ self.x, F @ self.P @ F.T + G @ G.T * ACCELERATION ** 2
        self.seen_by = ""

    def surprise(self, gap, H, R):
        """Mahalanobis distance: the gap, compared to the gap that the doubts allow.
        The second number is a penalty for vague tracks: without it, a lost track accepts everything."""
        S = H @ self.P @ H.T + R
        return gap @ np.linalg.solve(S, gap), np.log(np.linalg.det(S))

    def correct(self, gap, H, R):
        """The same correction for both sensors. Only the gap, H and R change."""
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        self.x = self.x + K @ gap
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T

    def learn_size(self, true_distance, guessed_distance):
        """Both sensors see the object: the lidar teaches the camera how tall this one really is."""
        self.lessons += 1
        self.size += (true_distance / guessed_distance - self.size) / min(self.lessons, 20)

    def camera_doubt(self):
        """The learned size only matters when the lidar is missing: it comes from the lidar, so it is not a second opinion."""
        return LEARNED if self.lessons >= 5 and not self.lidar_works else CAMERA_DISTANCE[self.kind]

    def heading(self, default):
        return np.arctan2(self.x[3], self.x[2]) if np.hypot(*self.x[2:]) > 1.5 else default


def half_depth(kind, heading, angle):
    """The lidar touches the visible face. The center is further, by half of the object seen from here."""
    length, width = SIZE[kind]
    return (length * abs(np.cos(heading - angle)) + width * abs(np.sin(heading - angle))) / 2


def lidar_gap(t, group, pose):
    """LINEAR sensor: it measures the position itself, H just picks x and y."""
    angle = np.arctan2(*group.mean(0)[::-1])
    along, across = (group @ rotation(angle)).T
    center = np.array([np.percentile(along, 10) + half_depth(t.kind, t.heading(pose[2]) - pose[2], angle),
                       (across.min() + across.max()) / 2])
    R = np.eye(2) * LIDAR_ERROR[t.kind] ** 2
    return pose[:2] + rotation(pose[2] + angle) @ center - t.x[:2], np.eye(2, 4), R


def camera_gap(t, seen, pose):
    """CURVED sensor: it measures an angle and a distance. H is the slope of these curves at the predicted position."""
    dx, dy = t.x[:2] - pose[:2]
    d = np.hypot(dx, dy)
    angle = seen["angle"] + pose[2] - np.arctan2(dy, dx)
    gap = np.array([(angle + np.pi) % (2 * np.pi) - np.pi, seen["distance"] * t.size - d])
    H = np.array([[-dy / d ** 2, dx / d ** 2, 0, 0],
                  [dx / d, dy / d, 0, 0]])
    return gap, H, np.diag([CAMERA_ANGLE, t.camera_doubt() * d]) ** 2


def who_gap(t, seen, pose):
    """To decide who is who, the distance of the lidar points inside the camera box is better than a guess."""
    gap, H, R = camera_gap(t, seen, pose)
    if seen["lidar"]:
        center = seen["lidar"] + half_depth(t.kind, t.heading(pose[2]) - pose[2], seen["angle"])
        gap[1] = center - np.hypot(*(t.x[:2] - pose[:2]))
        R[1, 1] = LIDAR_IN_BOX ** 2
    return gap, H, R


class Fusion:
    def __init__(self, sequence, dt=.1035):
        self.s, self.dt, self.tracks, self.next_number = sequence, dt, [], 1

    def match(self, tracks, measures, gap, allowed, who_gap=None):
        """Decides who is who with who_gap, then corrects each track with gap."""
        who_gap = who_gap or gap
        if not tracks or not measures:
            return
        c = np.full((len(tracks), len(measures)), 1e3)
        for i, t in enumerate(tracks):
            for j, m in enumerate(measures):
                if allowed(t, m):
                    far, vague = t.surprise(*who_gap(t, m))
                    if far < GATE:
                        c[i, j] = far + vague
        for i, j in zip(*linear_sum_assignment(c)):
            if c[i, j] < 1e3:
                tracks[i].correct(*gap(tracks[i], measures[j]))
                yield tracks[i], measures[j]

    def update(self, k, seen, groups, points):
        """seen: camera objects or None. groups: lidar groups or None (sensor cut off)."""
        pose = self.s.poses[k]
        for t in self.tracks:
            t.predict(self.dt)
            t.box, t.lidar_works = None, groups is not None
        guesses, left = {}, []
        # The camera first: its precise direction tells the lidar where to look, and not at the barrier next to the car
        if seen is not None:
            whole = [o for o in seen if not o["cut"]]
            pixels = None if points is None else project(points, self.s.P, self.s.T, (375, 1242))
            for o in whole:
                o["lidar"] = None if pixels is None else distance(o["box"], *pixels)
            for t, o in self.match(self.tracks, whole, lambda t, o: camera_gap(t, o, pose),
                                   lambda t, o: o["kind"] in SAME[t.kind], lambda t, o: who_gap(t, o, pose)):
                t.seen_by += "C"
                t.box, t.unnamed = o["box"], 0
                t.votes[o["kind"]] = t.votes.get(o["kind"], 0) + o["score"]
                guesses[t.number] = o
            used = {id(o) for o in guesses.values()}
            left = [o for o in whole if id(o) not in used and o["score"] > .5]
        if groups is not None:
            places = [pose[:2] + rotation(pose[2]) @ g.mean(0) for g in groups]
            near = {(id(t), id(g)) for t in self.tracks for g, c in zip(groups, places) if np.hypot(*(t.x[:2] - c)) < 6}
            for t, _ in self.match(self.tracks, groups, lambda t, g: lidar_gap(t, g, pose),
                                   lambda t, g: (id(t), id(g)) in near):
                t.seen_by += "L"
                if t.number in guesses:
                    t.learn_size(np.hypot(*(t.x[:2] - pose[:2])), guesses[t.number]["distance"])
        self.create(left, pose)
        for t in self.tracks:
            t.hits, t.misses = (t.hits + 1, 0) if t.seen_by else (t.hits, t.misses + 1)
            # The lidar alone cannot say what it follows: a working camera must confirm the object from time to time
            t.unnamed += seen is not None and "C" not in t.seen_by
        self.tracks = [t for t in self.tracks if max(t.misses, t.unnamed) <= (MAX_MISSES if t.hits >= MIN_HITS else 1)]
        return [t for t in self.tracks if t.hits >= MIN_HITS]

    def create(self, objects, pose):
        """The camera names a new object. The lidar places it, if it is there."""
        for o in objects:
            d, doubt = o["distance"], CAMERA_DISTANCE[o["kind"]] * o["distance"]
            if o["lidar"]:
                d, doubt = o["lidar"] + half_depth(o["kind"], 0, o["angle"]), LIDAR_IN_BOX
            position = pose[:2] + rotation(pose[2] + o["angle"]) @ [d, 0]
            if d < 50 and all(np.hypot(*(t.x[:2] - position)) > 1.5 for t in self.tracks):
                self.tracks.append(Track(self.next_number, o["kind"], position, doubt))
                self.next_number += 1
