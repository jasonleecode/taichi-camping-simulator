"""Wind, water and fire in a Taichi-rendered woodland. Run with /usr/bin/python3."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import taichi as ti

from woodland_birds import BIRD, BirdFlights, add_bird_meshes

W, H, SHADOW = 960, 600, 768
BARK, LEAF, GROUND, ROCK, GRASS, WATER, CHAR, CAR, GLASS, GLOSS, CANVAS, TENT_FABRIC = (
    range(12)
)
VEHICLES = ("jimny", "suzuki_jimny")
TARP_ROWS, TARP_COLS = 19, 15
TENT_CENTER = np.array([-5.90, 0.0, 4.57])
TREE = np.array([-1.85, 0.0, -1.35])
FIRE_X, FIRE_Z = -2.12, 2.75
MAIN_TREE_SCALE = 1.18
FLOW_ORIGIN = (-2.5, -22.0)
FLOW_STEP = 0.055
FLOW_SHAPE = (144, 740)
DEFAULT_CYCLE = 300.0
MIN_CYCLE = 30.0
rng = np.random.default_rng(7432)


def channel(z):
    return 1.22 + 0.39 * np.sin(0.54 * z) + 0.15 * np.sin(1.12 * z)


def width(z):
    return 1.06 + 0.12 * np.cos(0.66 * z)


def level(z):
    return 0.53 - 0.70 * (0.5 + 0.5 * np.tanh((z - 1.38) / 0.17)) - 0.016 * z


def terrain(x, z):
    d = np.abs(x - channel(z)) - width(z)
    bank = np.clip((d + 0.16) / 0.65, 0, 1)
    noise = 0.055 * np.sin(x * 3.8 + z) * np.cos(z * 2.3) + 0.04 * np.cos(z * 4.8 - x)
    return (
        level(z)
        - 0.48
        + bank * (0.82 + noise)
        + np.maximum(d - 0.45, 0) * 0.048
        + np.clip((d - 0.4) * 0.7, 0, 1) * (0.53 - 0.016 * z - level(z))
    )


FIRE_Y = float(terrain(FIRE_X, FIRE_Z))
TREE[1] = terrain(TREE[0], TREE[2]) - 0.12


def unit(p):
    return p / max(np.linalg.norm(p), 1e-9)


def basis(direction):
    a = unit(np.cross(direction, [0.31, 0.15, 0.94]))
    return a, unit(np.cross(direction, a))


def river_current(obstacles):
    """Sample potential flow around each stone, with a velocity deficit in its wake."""
    x, z = np.meshgrid(
        FLOW_ORIGIN[0] + np.arange(FLOW_SHAPE[0]) * FLOW_STEP,
        FLOW_ORIGIN[1] + np.arange(FLOW_SHAPE[1]) * FLOW_STEP,
        indexing="ij",
    )
    speed = 0.68 + 0.31 * np.exp(-3.0 * (z - 1.48) ** 2)
    vx = speed * (
        0.39 * 0.54 * np.cos(0.54 * z) + 0.15 * 1.12 * np.cos(1.12 * z)
    ) - 0.15 * (x - channel(z))
    vz = speed.copy()
    wake = np.zeros_like(x)
    for cx, cz, rx, rz in obstacles:
        dx, dz = (x - cx) / rx, (z - cz) / rz
        squared = np.maximum(1.0, dx * dx + dz * dz)
        # Doublet for a cylinder in scaled coordinates, oriented to the incoming flow.
        uz = 0.68 + 0.31 * np.exp(-3.0 * (cz - 1.48) ** 2)
        ux = uz * (
            0.39 * 0.54 * np.cos(0.54 * cz) + 0.15 * 1.12 * np.cos(1.12 * cz)
        ) - 0.15 * (cx - channel(cz))
        dot = dx * ux / rx + dz * uz / rz
        vx += ux / squared - 2 * rx * dx * dot / squared**2
        vz += uz / squared - 2 * rz * dz * dot / squared**2
        across = dx - (ux / uz) * rz / rx * dz
        downstream = np.maximum(0.0, dz)
        trail = (
            np.clip(dz, 0, 1)
            * np.exp(-downstream / 3.8)
            * np.exp(-((across / (0.65 + 0.12 * downstream)) ** 2))
        )
        vz -= 0.36 * uz * trail
        wake = np.maximum(
            wake, trail + 0.62 * np.exp(-(((np.sqrt(squared) - 1.12) / 0.30) ** 2))
        )
    return np.stack([vx, np.maximum(0.06, vz), np.minimum(1.0, wake)], axis=-1).astype(
        np.float32
    )


ON_TARP, ON_CAR = 4, 5
LEAF_GAP = 0.012
COLLISION_CELL = 0.24


def vehicle_collision_grid(vertices, faces, origin, shape):
    """Index the parked mesh by its horizontal footprint, retaining glass and vertical faces."""
    points = vertices[faces][:, :, (0, 2)]
    lo = np.floor((points.min(axis=1) - origin) / COLLISION_CELL).astype(int)
    hi = np.floor((points.max(axis=1) - origin) / COLLISION_CELL).astype(int)
    bins = [[] for _ in range(shape[0] * shape[1])]
    for face, ((x0, z0), (x1, z1)) in enumerate(zip(lo, hi)):
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                bins[x * shape[1] + z].append(face)
    offsets = np.r_[0, np.cumsum([len(b) for b in bins])].astype(np.int32)
    return offsets, np.fromiter(
        (i for b in bins for i in b), np.int32, count=int(offsets[-1])
    )


class Mesh:
    def __init__(self):
        self.vertices, self.normals, self.colors = [], [], []
        self.faces, self.materials, self.owners = [], [], []
        self.leaves = []
        self.obstacles = []

    def add(self, p, n, c, material, owner=-1):
        self.vertices.append(p)
        self.normals.append(n)
        self.colors.append(c)
        self.materials.append(material)
        self.owners.append(owner)
        return len(self.vertices) - 1

    def quad(self, a, b, c, d):
        self.faces.extend(((a, b, c), (a, c, d)))

    def wood(self, start, end, radius, end_radius, bend, material=BARK):
        direction = unit(end - start)
        a, b = basis(direction)
        count = 12 if radius > 0.16 else (4 if radius < 0.01 else 7)
        prev = []
        for j in range(5):
            t = j / 4
            center = start + (end - start) * t + bend * np.sin(t * np.pi)
            ring = []
            for k in range(count):
                angle = 2 * np.pi * k / count
                n = a * np.cos(angle) + b * np.sin(angle)
                r = (radius * (1 - t) + end_radius * t) * (
                    1 + 0.09 * np.cos(5 * angle + 0.5 * t)
                )
                tint = np.array([0.32, 0.227, 0.145]) * (0.87 + 0.18 * np.cos(k * 5.8))
                if material == CHAR:
                    tint = np.array([0.16, 0.10, 0.067])
                ring.append(self.add(center + r * n, n, tint, material))
            if prev:
                for k in range(count):
                    self.quad(prev[k - 1], prev[k], ring[k], ring[k - 1])
            prev = ring
        self.faces.extend((prev[0], prev[k], prev[k + 1]) for k in range(1, count - 1))

    def leaf(self, root, direction):
        idx = len(self.leaves)
        self.leaves.append(root)
        side = unit(np.cross(direction, [0, 1, 0]))
        n = unit(np.cross(side, direction))
        if n[1] < 0:
            n = -n
        length = rng.uniform(0.14, 0.224)
        cross = side * length * rng.uniform(0.23, 0.34)
        tip = direction * length
        c = np.array([0.27, 0.39, 0.115]) * rng.uniform(0.70, 1.25)
        c += np.array([0.055, 0.027, -0.009]) * rng.uniform(-1, 1)
        outline = [
            root,
            root + 0.31 * tip - cross * 0.76,
            root + 0.63 * tip - cross,
            root + tip,
            root + 0.63 * tip + cross,
            root + 0.31 * tip + cross * 0.76,
        ]
        mid = self.add(root + 0.48 * tip + n * 0.015, n, c * 1.22, LEAF, idx)
        ids = [
            self.add(p, unit(n + 0.22 * unit(p - root - 0.47 * tip)), c, LEAF, idx)
            for p in outline
        ]
        self.faces.extend((mid, ids[k - 1], ids[k]) for k in range(6))

    def twig(self, start, direction, length, radius, depth):
        end = start + direction * length
        bend = np.array([-0.05, 0.08, 0.035]) * length
        self.wood(start, end, radius, radius * 0.51, bend)
        side, across = basis(direction)
        if depth:
            turn = rng.uniform(0, 6.28)
            for k in range(3):
                a = turn + 2.095 * k
                t = 0.53 + 0.22 * k
                origin = start + t * (end - start) + bend * np.sin(t * np.pi)
                d = unit(
                    direction * 0.69
                    + (side * np.cos(a) + across * np.sin(a)) * 0.77
                    + np.array([0, 0.17 if depth > 1 else -0.1, 0])
                )
                self.twig(
                    origin,
                    d,
                    length * rng.uniform(0.60, 0.78),
                    radius * 0.50,
                    depth - 1,
                )
        else:
            for k in range(15):
                t = 0.07 + 0.93 * k / 14
                a = k * 2.4
                radial = side * np.cos(a) + across * np.sin(a)
                p = start + t * (end - start) + bend * np.sin(t * np.pi)
                stalk = unit(direction * 0.43 + radial * 0.85) * rng.uniform(0.10, 0.21)
                if k % 3 == 0:
                    self.wood(p, p + stalk, 0.008, 0.003, np.zeros(3))
                for s in (-1, 1):
                    d = unit(
                        radial * 0.65
                        + direction * rng.uniform(-0.3, 0.65)
                        + side * 0.62 * s
                        + [0, -0.48, 0]
                    )
                    self.leaf(p + stalk * 0.8, d)

    def rock(self, center, radii, tint):
        phase = rng.uniform(0, 6)
        rings = []
        for j in range(7):
            lat = -1.55 + j * 3.10 / 6
            ring = []
            for k in range(11):
                a = k * 2 * np.pi / 11
                n = np.array(
                    [np.cos(lat) * np.cos(a), np.sin(lat), np.cos(lat) * np.sin(a)]
                )
                v = center + n * radii * (
                    1
                    + 0.10 * np.sin(3 * a + phase) * np.cos(lat)
                    + 0.06 * np.cos(5 * lat + a)
                )
                ring.append(
                    self.add(v, unit(n / radii), tint * rng.uniform(0.96, 1.04), ROCK)
                )
            if rings:
                for k in range(11):
                    self.quad(rings[-1][k - 1], rings[-1][k], ring[k], ring[k - 1])
            rings.append(ring)

    def landscape(self):
        # Follow both banks with the mesh so the narrow waterfall lip stays resolved.
        zs = np.unique(
            np.r_[
                np.r_[
                    np.linspace(-75, -24, 24, endpoint=False), np.linspace(-24, 17, 179)
                ],
                np.linspace(0.72, 2.03, 28),
            ]
        )
        for mat in (GROUND, WATER):
            prev = []
            xs = (
                np.r_[
                    np.linspace(-25, -1.6, 28),
                    np.linspace(-1.55, 1.55, 43),
                    np.linspace(1.6, 25, 28),
                ]
                if mat == GROUND
                else np.linspace(-1.36, 1.36, 29)
            )
            for z in zs:
                row = []
                for u in xs:
                    x = channel(z) + u * width(z)
                    y = terrain(x, z) if mat == GROUND else level(z)
                    n = [0, 1, 0]
                    if mat == GROUND:
                        n = unit(
                            np.array(
                                [
                                    terrain(x - 0.03, z) - terrain(x + 0.03, z),
                                    0.06,
                                    terrain(x, z - 0.03) - terrain(x, z + 0.03),
                                ]
                            )
                        )
                    row.append(self.add((x, y, z), n, (0.31, 0.32, 0.16), mat))
                if prev:
                    for k in range(1, len(row)):
                        self.quad(prev[k - 1], row[k - 1], row[k], prev[k])
                prev = row
        for _ in range(155):
            z = rng.uniform(-12, 10)
            x = channel(z) + rng.choice([-1, 1]) * rng.uniform(0.82, 1.8) * width(z)
            r = rng.uniform(0.065, 0.43)
            self.rock(
                [x, terrain(x, z) - 0.04, z],
                np.array([r * 1.25, r * 0.8, r]),
                np.array([0.39, 0.365, 0.31]) * rng.uniform(0.70, 1.13),
            )
        for _ in range(4000):
            x, z = rng.uniform(-9, 8), rng.uniform(-10, 8)
            if (
                abs(x - channel(z)) < width(z) + 0.32
                or math.hypot(x - FIRE_X, z - FIRE_Z) < 0.72
            ):
                continue
            y = terrain(x, z) - 0.025
            c = np.array([0.29, 0.37, 0.14]) * rng.uniform(0.7, 1.2)
            for _ in range(3):
                a = rng.uniform(0, 6.28)
                d = np.array([np.cos(a), 0, np.sin(a)])
                p = np.array([x, y, z]) + d * 0.035
                h = rng.uniform(0.09, 0.26)
                s = np.array([-d[2], 0, d[0]]) * 0.017
                if math.hypot(x - TENT_CENTER[0], z - TENT_CENTER[2]) < 1.46:
                    continue
                ids = [
                    self.add(q, (0, 0.9, 0.35), c * f, GRASS)
                    for q, f in (
                        (p - s, 0.6),
                        (p + s, 0.64),
                        (p + d * h * 0.55 + [0, h, 0], 1.25),
                    )
                ]
                self.faces.append(ids)

    def river_stones(self):
        layout = np.random.default_rng()
        for reach in np.linspace(-16.5, 9.0, 18):
            z = reach + layout.uniform(-0.22, 0.22)
            # Keep the falling sheet free, placing stones above and below the drop.
            if abs(z - 1.38) < 0.69:
                continue
            r = layout.uniform(0.18, 0.47)
            rx, rz = r * layout.uniform(0.88, 1.24), r * layout.uniform(0.82, 1.16)
            free_width = max(0.12, width(z) - 1.16 * rx - 0.14)
            x = channel(z) + layout.uniform(-free_width, free_width)
            bed = terrain(x, z)
            top = level(z) + r * layout.uniform(0.29, 0.66)
            ry = (top - bed + 0.08) * 0.5
            cy = top - ry
            self.rock(
                np.array([x, cy, z]),
                np.array([rx, ry, rz]),
                np.array([0.37, 0.37, 0.32]) * layout.uniform(0.74, 1.12),
            )
            # Envelope of the irregular mesh at the waterline, including leaf clearance.
            wet = np.sqrt(max(0.1, 1.0 - ((level(z) - cy) / (1.16 * ry)) ** 2))
            self.obstacles.append(
                (x, z, 1.16 * rx * wet + 0.045, 1.16 * rz * wet + 0.045)
            )

    def bank_trees(self):
        for side, depths in (
            (-1, (-4.8, -9.6, -14.7, -22.0)),
            (1, (-2.9, -7.8, -13.2, -19.4)),
        ):
            setbacks = (4.0, 1.8, 4.2, 2.5) if side < 0 else (1.6, 3.4, 1.1, 4.1)
            for z, setback in zip(depths, setbacks):
                x = channel(z) + side * (width(z) + setback + rng.uniform(-0.32, 0.32))
                base = np.array([x, terrain(x, z) - 0.07, z])
                scale = rng.uniform(0.68, 1.24)
                trunk = base + np.array([rng.uniform(-0.13, 0.13), 2.25, 0.06]) * scale
                self.wood(
                    base,
                    trunk,
                    0.24 * scale,
                    0.12 * scale,
                    np.array([-0.1, 0.0, 0.035]) * scale,
                )
                offset = rng.uniform(0.0, 6.28)
                for k in range(6):
                    a = offset + k * 2.4
                    direction = unit(np.array([np.cos(a), 0.51 + 0.19 * k, np.sin(a)]))
                    origin = base + (trunk - base) * (0.49 + 0.10 * k)
                    self.twig(
                        origin,
                        direction,
                        scale * rng.uniform(1.20, 1.59),
                        0.108 * scale,
                        2,
                    )

    @staticmethod
    def vehicle_mesh(name):
        asset = Path(__file__).resolve().parent / "assets" / name / "camp_jimny.npz"
        with np.load(asset) as model:
            vertices = model["vertices"]
            # Fit the parked car's rigid pose to the ground at all four tire footprints.
            center = np.array([-4.40, 0.18])
            yaw = math.radians(57.0)
            heading = np.array([math.sin(yaw), math.cos(yaw)])
            right = np.array([heading[1], -heading[0]])
            wheels = []
            for side in (-1, 1):
                for axle in (-1, 1):
                    tread = vertices[
                        (vertices[:, 0] * side > 0)
                        & (vertices[:, 2] * axle > 0)
                        & (vertices[:, 1] < 0.014)
                    ]
                    wx, _, wz = tread.mean(axis=0)
                    wheels.append(center + wx * right + wz * heading)
            wheels = np.asarray(wheels)
            plane = np.column_stack((wheels - center, np.ones(4)))
            dx, dz, height = np.linalg.lstsq(
                plane, terrain(wheels[:, 0], wheels[:, 1]), rcond=None
            )[0]
            up = unit(np.array([-dx, 1.0, -dz]))
            forward = unit(
                np.array([heading[0], dx * heading[0] + dz * heading[1], heading[1]])
            )
            axes = np.stack([np.cross(up, forward), up, forward])
            return (
                np.asarray(
                    vertices @ axes + [center[0], height - 0.012, center[1]], np.float32
                ),
                np.asarray(model["normals"] @ axes, np.float32),
                model["colors"],
                np.array([CAR, GLASS, GLOSS], np.int32)[model["finish"]],
                model["faces"],
            )

    def campsite(self):
        self.vehicles = {k: self.vehicle_mesh(k) for k in VEHICLES}
        nv = max(len(m[0]) for m in self.vehicles.values())
        nf = max(len(m[4]) for m in self.vehicles.values())
        self.car_vertex = len(self.vertices)
        self.car_face = len(self.faces)
        # Reserve a single slot: changing cars doesn't rebuild the forest or reset time.
        verts, normals, colors, mats, faces = self.vehicles[VEHICLES[0]]
        self.vertices.extend(np.pad(verts, ((0, nv - len(verts)), (0, 0)), mode="edge"))
        self.normals.extend(
            np.pad(normals, ((0, nv - len(verts)), (0, 0)), mode="edge")
        )
        self.colors.extend(np.pad(colors, ((0, nv - len(verts)), (0, 0)), mode="edge"))
        self.materials.extend(np.pad(mats, (0, nv - len(verts)), mode="edge"))
        self.owners.extend([-1] * nv)
        self.faces.extend(
            np.pad(faces, ((0, nf - len(faces)), (0, 0))) + self.car_vertex
        )

        # A folding camp chair faces the fire on the dry bank beside the car.
        cx, cz = -3.60, 2.75
        base = np.array([cx, terrain(cx, cz), cz])

        def chair_point(side, height, front):
            return base + [front, height, side]

        frame_color = (0.26, 0.29, 0.27)
        for side in (-0.27, 0.27):
            for start, end in (
                ((side, 0.0, -0.26), (side, 0.49, 0.24)),
                ((side, 0.0, 0.29), (side, 0.92, -0.35)),
            ):
                a, b = chair_point(*start), chair_point(*end)
                u, v = basis(unit(b - a))
                rings = []
                for center_point in (a, b):
                    ring = []
                    for k in range(6):
                        n = u * math.cos(k * math.tau / 6) + v * math.sin(
                            k * math.tau / 6
                        )
                        ring.append(
                            self.add(center_point + n * 0.018, n, frame_color, GLOSS)
                        )
                    rings.append(ring)
                for k in range(6):
                    self.quad(
                        rings[0][k - 1], rings[0][k], rings[1][k], rings[1][k - 1]
                    )
        last = None
        for height, front in (
            (0.90, -0.35),
            (0.67, -0.30),
            (0.40, -0.22),
            (0.37, 0.0),
            (0.47, 0.24),
        ):
            row = []
            for side in (-0.27, 0.0, 0.27):
                sag = 0.034 if side == 0 else 0.0
                row.append(
                    self.add(
                        chair_point(side, height - sag, front),
                        unit(np.array([0.50, 1.0, 0.0])),
                        (0.38, 0.31, 0.17),
                        CAR,
                    )
                )
            if last is not None:
                for k in (1, 2):
                    self.quad(last[k - 1], last[k], row[k], row[k - 1])
            last = row

    def strut(self, a, b, r, color):
        direction = unit(b - a)
        u, v = basis(direction)
        rings = []
        for point in (a, b):
            ring = []
            for k in range(6):
                angle = k * math.tau / 6
                n = u * math.cos(angle) + v * math.sin(angle)
                ring.append(self.add(point + r * n, n, color, CAR))
            rings.append(ring)
        for k in range(6):
            self.quad(rings[0][k - 1], rings[0][k], rings[1][k], rings[1][k - 1])

    def guyline(self, top, direction, reach):
        direction = unit(direction)
        foot = top + direction * reach
        foot[1] = terrain(foot[0], foot[2]) + 0.035
        loop = top + unit(foot - top) * 0.085
        buckle = foot * 0.63 + loop * 0.37
        self.strut(top, loop, 0.016, (0.19, 0.17, 0.12))
        self.strut(loop, foot, 0.006, (0.75, 0.59, 0.36))
        self.strut(buckle, buckle + unit(top - foot) * 0.052, 0.014, (0.42, 0.29, 0.20))
        self.strut(
            foot - 0.04 * direction,
            foot + 0.018 * direction + [0, 0.076, 0],
            0.010,
            (0.47, 0.32, 0.19),
        )

    def shelter(self):
        along = unit(np.array([0.76, 0.0, 0.65]))
        across = np.array([-along[2], 0.0, along[0]])
        center = np.array([-6.06, 0.0, 1.37])
        ground = terrain(center[0], center[2])
        self.tarp_face = len(self.faces)
        self.tarp_start = len(self.vertices)
        anchors = []
        for i in range(TARP_ROWS):
            u = 2 * i / (TARP_ROWS - 1) - 1
            for j in range(TARP_COLS):
                v = 2 * j / (TARP_COLS - 1) - 1
                wing = abs(v)
                # Six tie-outs and inward-curving hems put tension along the bias of the cloth.
                half_length = 2.03 - 0.88 * wing - 0.13 * math.sin(math.pi * wing)
                half_width = 1.38 - 0.22 * (1 - u * u)
                p = center + u * half_length * along + v * half_width * across
                ridge = 2.52 + 0.13 * u - 0.16 * (1 - u * u)
                fall = 0.77 if v < 0 else 1.00
                p[1] = (
                    ground + ridge - fall * wing**0.86 - 0.08 * math.sin(math.pi * wing)
                )
                reinforced = abs(u) > 0.83 and (wing < 0.17 or wing > 0.82)
                seam = (
                    j == TARP_COLS // 2
                    or i in (0, TARP_ROWS - 1)
                    or j in (0, TARP_COLS - 1)
                )
                color = (
                    (0.41, 0.37, 0.28)
                    if reinforced
                    else ((0.60, 0.54, 0.42) if seam else (0.77, 0.72, 0.59))
                )
                idx = self.add(p, [0.0, 1.0, 0.0], color, CANVAS)
                if i and j:
                    self.quad(idx - TARP_COLS - 1, idx - 1, idx, idx - TARP_COLS)
                if abs(u) == 1 and (wing == 1 or j == TARP_COLS // 2):
                    anchors.append((p, u, v))
        for top, u, v in anchors:
            if v == 0:
                foot = top.copy()
                foot[1] = terrain(foot[0], foot[2])
                self.strut(foot, top + [0, 0.045, 0], 0.020, (0.32, 0.30, 0.27))
                for sign in (-1, 1):
                    self.guyline(top, u * along + 0.42 * sign * across, 1.10)
            else:
                self.guyline(top, 0.55 * u * along + v * across, 0.93)
        self.dome_tent()

    def dome_tent(self):
        center = TENT_CENTER
        front = unit(np.array([0.94, 0.0, 0.34]))
        side = np.array([front[2], 0.0, -front[0]])
        floor = terrain(center[0], center[2])

        def point(x, y, z):
            p = center + side * x + front * z
            p[1] = floor + y + max(0.0, 1.0 - y / 0.45) * (terrain(p[0], p[2]) - floor)
            return p

        def door_height(a, fly):
            # A rolled-back left leaf exposes the inner door; the opposite fly panel
            # is still staked out as a sloping vestibule.
            offset = -0.22 if fly else -0.15
            width = 1.00 if fly else 0.70
            q = min(1.0, abs(a - offset) / width)
            return (0.66 if fly else 0.51) * max(0.0, 1 - q * q) ** 0.75

        def surface(a, t, fly):
            bottom = door_height(a, fly)
            latitude = (bottom + (1.0 - bottom) * t) * math.pi * 0.5
            sx, sz = math.sin(a), math.cos(a)
            radial = max(0.0, math.cos(latitude))
            x = math.copysign(abs(sx) ** 0.77, sx) * (1.32 if fly else 1.15)
            z = math.copysign(abs(sz) ** 0.80, sz) * (1.06 if fly else 0.88)
            if fly:
                # Stake the front edge forward but let the upper fly follow the poles.
                z += 0.60 * max(0.0, sz) ** 4 * radial**2
            tension = 0.022 * math.sin(4 * a + 0.45) * math.sin(2 * latitude)
            pleat = 0.011 * math.cos(a * 38 + 2 * latitude) * radial**5
            r = radial * (1.0 + tension + pleat)
            return point(
                x * r,
                (0.13 if fly else 0.075) + (1.22 if fly else 1.13) * math.sin(latitude),
                z * r,
            )

        segments, levels = 64, 12
        angles = np.linspace(-math.pi, math.pi, segments + 1)

        def add_shell(fly):
            previous = None
            for k, a in enumerate(angles):
                strip = []
                for j in range(levels + 1):
                    t = j / levels
                    p = surface(a, t, fly)
                    tangent = surface(a + 0.001, t, fly) - surface(a - 0.001, t, fly)
                    rise = surface(a, min(1.0, t + 0.001), fly) - surface(
                        a, max(0.0, t - 0.001), fly
                    )
                    n = (
                        unit(np.cross(tangent, rise))
                        if j < levels
                        else np.array([0.0, 1.0, 0.0])
                    )
                    if fly:
                        panel = (
                            0.95
                            + 0.045 * math.cos(3 * a + 0.4)
                            + 0.025 * math.cos(7 * a)
                        )
                        # Small directional folds gather near pegged hems and disappear towards the crown.
                        tint = (
                            np.array([0.46, 0.51, 0.34])
                            * panel
                            * (1 + 0.045 * math.cos(35 * a + 5 * t) * (1 - t) ** 2)
                        )
                        if j == 0:
                            tint *= 0.67
                    else:
                        tint = (0.23, 0.255, 0.23) if j < 9 else (0.52, 0.52, 0.44)
                    strip.append(self.add(p, n, tint, TENT_FABRIC))
                if previous:
                    for j in range(levels):
                        self.quad(previous[j], strip[j], strip[j + 1], previous[j + 1])
                previous = strip

        add_shell(False)
        add_shell(True)
        # The waterproof tub wraps up the sides; its floor is visible through the door.
        base_center = self.add(point(0, 0.035, 0), [0, 1, 0], (0.19, 0.17, 0.14), CAR)
        prev = None
        for a in angles:
            x = 1.12 * math.copysign(abs(math.sin(a)) ** 0.77, math.sin(a))
            z = 0.86 * math.copysign(abs(math.cos(a)) ** 0.80, math.cos(a))
            n = unit(x * side + z * front)
            rim = self.add(point(x, 0.164, z), n, (0.42, 0.205, 0.14), TENT_FABRIC)
            foot = self.add(point(x, 0.035, z), n, (0.30, 0.145, 0.10), TENT_FABRIC)
            if prev:
                self.quad(prev[0], prev[1], rim, foot)
                self.faces.append((base_center, prev[0], foot))
            prev = (foot, rim)

        # Leave one half of the porch open. Model the rolled fly, zipper binding,
        # pole sleeves and ties along the actual curved panel boundaries.
        for fly, lo, hi, r, color in (
            (True, -1.24, -0.22, 0.034, (0.42, 0.46, 0.30)),
            (True, -0.22, 0.82, 0.012, (0.27, 0.29, 0.21)),
            (False, -0.84, 0.56, 0.013, (0.67, 0.64, 0.51)),
        ):
            path = [
                surface(a, 0.0, fly) + [0, 0.008, 0] for a in np.linspace(lo, hi, 21)
            ]
            for k, (a, b) in enumerate(zip(path, path[1:])):
                tie = (0.19, 0.20, 0.16) if r > 0.02 and k in (5, 14) else color
                self.strut(a, b, r, tie)
        # One unrolled vestibule leaf runs from the brow to a separate front
        # stake. The zip edge stands forward of the inner door along its length.
        tip = point(0.26, 0.055, 1.62)
        previous = None
        for k in range(15):
            f = k / 14
            a = -0.22 + 1.04 * f
            rim = surface(a, 0.0, True)
            row = []
            for j in range(6):
                v = j / 5
                p = (1 - v) * rim + v * tip
                p[1] -= 0.050 * math.sin(math.pi * v) * math.sin(math.pi * f)
                tangent = surface(a + 0.002, 0.0, True) - surface(a - 0.002, 0.0, True)
                n = unit(np.cross(tip - rim, tangent))
                if n[1] < 0:
                    n = -n
                c = np.array([0.52, 0.545, 0.375]) * (
                    1.0 - 0.08 * v + 0.023 * math.cos(12 * f + 8 * v)
                )
                row.append(self.add(p + [0, 0.009, 0], n, c, TENT_FABRIC))
            if previous:
                for j in range(5):
                    self.quad(previous[j], row[j], row[j + 1], previous[j + 1])
            previous = row
        self.strut(surface(-0.22, 0.0, True), tip, 0.012, (0.31, 0.28, 0.20))
        self.guyline(tip, 0.22 * side + front, 0.28)
        for a in (-2.38, -0.98, 0.90, 2.47):
            path = [
                surface(a + 0.10 * math.sin(t * math.pi), t, True) + [0, 0.009, 0]
                for t in np.linspace(0.0, 1.0, 15)
            ]
            for p, q in zip(path, path[1:]):
                self.strut(p, q, 0.008, (0.34, 0.37, 0.25))
            outward = side * math.sin(a) + front * math.cos(a)
            self.guyline(path[3], outward, 0.60)
        # A propped vent hood casts a shadow over a mesh slit in the outer fly.
        a = -1.48
        holes = [
            surface(a + d, t, True)
            for d, t in ((-0.23, 0.48), (0.23, 0.48), (0.18, 0.63), (-0.18, 0.63))
        ]
        outward = unit(
            math.sin(a) * side + math.cos(a) * front + np.array([0.0, 0.5, 0.0])
        )
        vent = [
            self.add(p + outward * 0.012, outward, (0.14, 0.16, 0.13), CAR)
            for p in holes
        ]
        self.quad(*vent)
        lid = [
            self.add(
                p + outward * (0.10 if i < 2 else 0.018) + [0, 0.014, 0],
                outward,
                (0.54, 0.56, 0.38),
                TENT_FABRIC,
            )
            for i, p in enumerate(holes)
        ]
        self.quad(*lid)
        for k in (0, 1):
            self.faces.append((vent[k], lid[k], lid[3 - k]))
        # A sleeping mat inside provides depth and scale at the open entrance.
        mat = [
            self.add(point(x, 0.09, z), [0.0, 1.0, 0.0], (0.30, 0.35, 0.34), CAR)
            for x, z in ((-0.75, -0.52), (0.68, -0.52), (0.68, 0.26), (-0.75, 0.26))
        ]
        self.quad(*mat)

    def build(self):
        self.landscape()
        tree_start = len(self.vertices)
        trunk = TREE + [0, 2.65, 0]
        self.wood(TREE, trunk, 0.38, 0.19, np.array([-0.16, 0, 0.06]))
        for k in range(9):
            a = k * 2.4
            d = np.array([np.cos(a), 0, np.sin(a)])
            foot = TREE + d * rng.uniform(0.65, 1.05)
            foot[1] = terrain(foot[0], foot[2]) - 0.07
            self.wood(TREE + [0, 0.4, 0], foot, 0.22, 0.045, np.array([0, -0.08, 0]))
        for k in range(9):
            a = k * 2.4
            t = (0.43 + 0.07 * k) if k < 8 else 1.0
            origin = (
                TREE
                + (trunk - TREE) * t
                + [-0.16 * np.sin(np.pi * t), 0, 0.06 * np.sin(np.pi * t)]
            )
            d = unit(np.array([np.cos(a), 0.40 + 0.12 * k, np.sin(a)]))
            self.twig(origin, d, 1.63 if k < 8 else 1.85, 0.16 - 0.006 * k, 3)
        self.vertices[tree_start:] = (
            TREE + (np.asarray(self.vertices[tree_start:]) - TREE) * MAIN_TREE_SCALE
        )
        self.leaves[:] = TREE + (np.asarray(self.leaves) - TREE) * MAIN_TREE_SCALE
        fire = np.array([FIRE_X, FIRE_Y, FIRE_Z])
        for k in range(10):
            a = k * 2 * np.pi / 10
            self.rock(
                fire + [0.49 * np.cos(a), 0.045, 0.49 * np.sin(a)],
                np.array([0.145, 0.108, 0.13]),
                np.array([0.27, 0.255, 0.225]),
            )
        for k in range(5):
            a = k * 2.4
            d = np.array([np.cos(a), 0, np.sin(a)])
            self.wood(
                fire + d * 0.37 + [0, 0.06, 0],
                fire - d * 0.21 + [0, 0.15 + 0.024 * k, 0],
                0.09,
                0.062,
                np.zeros(3),
                CHAR,
            )
        self.bank_trees()
        self.river_stones()
        self.campsite()
        self.shelter()
        self.bird_start, self.wing_weights = add_bird_meshes(self)
        return self


V3 = ti.math.vec3
FACE_BITS = 19
DEPTH_SCALE = 1825.0
FACE_MASK = (1 << FACE_BITS) - 1
EMPTY = 0xFFFFFFFF
FOCAL = H * 1.25


@ti.func
def saturate(x):
    return ti.min(1.0, ti.max(0.0, x))


@ti.func
def hash3(p):
    q = ti.math.fract(p * 0.1031)
    q += q.dot(q.yzx + 33.33)
    return ti.math.fract((q.x + q.y) * q.z)


@ti.func
def noise(p):
    i = ti.floor(p)
    f = p - i
    f = f * f * (3.0 - 2.0 * f)
    value = 0.0
    for a, b, c in ti.static(ti.ndrange(2, 2, 2)):
        w = ti.select(ti.Vector([a, b, c]) == 1, f, 1.0 - f)
        value += w.x * w.y * w.z * hash3(i + V3(a, b, c))
    return value


@ti.func
def wind_hash(index, seed):
    # Integer hashing keeps distant time knots and independent channels decorrelated.
    x = ti.cast(index, ti.u32) ^ seed
    x = (x ^ (x >> 16)) * ti.u32(0x7FEB352D)
    x = (x ^ (x >> 15)) * ti.u32(0x846CA68B)
    return ti.cast((x ^ (x >> 16)) >> 8, ti.f32) / 16777216.0


@ti.func
def wind_noise(t, seed):
    knot = ti.cast(ti.floor(t), ti.i32)
    f = ti.math.fract(t)
    return ti.math.mix(
        wind_hash(knot, seed), wind_hash(knot + 1, seed), f * f * (3.0 - 2.0 * f)
    )


@ti.data_oriented
class WindField:
    def __init__(self):
        self.seed = int(np.random.default_rng().integers(0, 2**32, dtype=np.uint32))
        self.grid = ti.Vector.field(2, ti.f32, (27, 37))
        self.at_fire = ti.Vector.field(3, ti.f32, ())
        self.time = None
        self.update(0.0)

    def update(self, t):
        if self.time != t:
            self.generate(t, self.seed)
            self.time = t

    @ti.kernel
    def generate(self, t: ti.f32, seed: ti.u32):
        for i, j in self.grid:
            pos = ti.math.vec2(i - 13, j - 22) * 1.4
            clock = t * 0.126 + 1.1 * wind_noise(t * 0.046, seed ^ 17)
            k = int(ti.floor(clock))
            f = ti.math.fract(clock)
            a = math.tau * wind_hash(k, seed ^ 31)
            b = math.tau * wind_hash(k + 1, seed ^ 31)
            turn = ti.atan2(ti.sin(b - a), ti.cos(b - a))
            heading = a + turn * f * f * (3.0 - 2.0 * f)
            axis = ti.math.vec2(ti.cos(heading), ti.sin(heading))
            # Gust fronts reach upwind vegetation before the rest of the campsite.
            passage = t - 0.27 * pos.dot(axis)
            gust = wind_noise(
                0.31 * passage + 0.75 * wind_noise(passage * 0.085, seed ^ 73),
                seed ^ 127,
            )
            gust = ti.math.smoothstep(0.24, 0.90, gust)
            speed = (
                0.04
                + 0.29 * wind_noise(t * 0.082, seed ^ 143)
                + gust * (0.72 + 0.91 * wind_noise(passage * 0.107, seed ^ 229))
            )
            eddy = wind_noise(
                passage * 0.39 + pos.x * 0.075 - pos.y * 0.054, seed ^ 307
            )
            heading += (eddy - 0.5) * 1.14
            axis = ti.math.vec2(ti.cos(heading), ti.sin(heading))
            # Only the downwind side of the trunk is sheltered, even after a reversal.
            offset = pos - ti.math.vec2(TREE[0], TREE[2])
            down = offset.dot(axis)
            cross = offset.x * axis.y - offset.y * axis.x
            shelter = saturate(down) * ti.exp(
                -0.19 * max(0.0, down) - 0.30 * cross * cross
            )
            self.grid[i, j] = axis * speed * (1.0 - 0.38 * shelter)
        self.at_fire[None] = self.at(V3(FIRE_X, FIRE_Y + 0.8, FIRE_Z))

    @ti.func
    def at(self, p):
        uv = ti.math.clamp(
            p.xz / 1.4 + ti.math.vec2(13, 22), 0.0, ti.math.vec2(25.999, 35.999)
        )
        cell = ti.cast(uv, ti.i32)
        f = uv - cell
        v = ti.math.mix(
            ti.math.mix(self.grid[cell], self.grid[cell + ti.Vector([1, 0])], f.x),
            ti.math.mix(self.grid[cell + ti.Vector([0, 1])], self.grid[cell + 1], f.x),
            f.y,
        )
        exposure = 0.80 + 0.30 * saturate((p.y - 0.5) / 5.0)
        return V3(v.x, 0.0, v.y) * exposure


@ti.func
def sway(p, t, air):
    h = saturate((p.y - TREE[1]) / 5.8)
    return (
        (0.24 * air + V3(0.0, 0.013 * air.norm(), 0.0))
        * h
        * h
        * (1.0 + 0.23 * ti.sin(2.6 * t + p.y * 0.7 + p.z * 0.5))
    )


@ti.func
def centerline(z):
    return 1.22 + 0.39 * ti.sin(0.54 * z) + 0.15 * ti.sin(1.12 * z)


@ti.func
def breadth(z):
    return 1.06 + 0.12 * ti.cos(0.66 * z)


@ti.func
def surface(z):
    return 0.53 - 0.70 * (0.5 + 0.5 * ti.tanh((z - 1.38) / 0.17)) - 0.016 * z


@ti.func
def ground_y(x, z):
    d = abs(x - centerline(z)) - breadth(z)
    n = 0.055 * ti.sin(x * 3.8 + z) * ti.cos(z * 2.3) + 0.04 * ti.cos(z * 4.8 - x)
    return (
        surface(z)
        - 0.48
        + saturate((d + 0.16) / 0.65) * (0.82 + n)
        + ti.max(d - 0.45, 0.0) * 0.048
        + saturate((d - 0.4) * 0.7) * (0.53 - 0.016 * z - surface(z))
    )


@ti.func
def sky(d):
    haze = ti.exp(-3.6 * ti.max(0.0, d.y))
    col = ti.math.mix(V3(0.30, 0.50, 0.69), V3(0.86, 0.84, 0.69), haze)
    angle = ti.atan2(d.x, d.z)
    # Overlapping wooded ridges fade towards the horizon. All layers are in
    # angular coordinates, so the backdrop stays coherent as the camera orbits.
    clear = 1.0
    for layer in ti.static(range(3)):
        scale = 8.0 + 5.0 * layer
        u = ti.sin(angle) * scale + layer * 19.0
        ridge = (
            0.08
            - 0.047 * layer
            + 0.030 * ti.sin(angle * (5 + layer) + layer)
            + 0.016 * ti.cos(angle * (12 + layer) + 0.8)
        )
        treetops = (
            noise(V3(u * 14.0, 1.0, 2.0)) * 0.011
            + noise(V3(u * 43.0, 2.0, 4.0)) * 0.005
        )
        mask = saturate((ridge + treetops - d.y) * 850.0)
        canopy = (
            noise(V3(u * 15.0, d.y * 150.0, 4.0)) * 0.6
            + noise(V3(u * 42.0, d.y * 530.0, 8.0)) * 0.4
        )
        forest = ti.math.mix(V3(0.56, 0.64, 0.64), V3(0.32, 0.43, 0.37), layer * 0.47)
        forest += (0.06 + 0.05 * layer) * (canopy - 0.5) + 0.035 * saturate(
            (ridge - d.y) * 12.0
        )
        clear *= 1.0 - mask
        col = ti.math.mix(col, forest, mask)
    return ti.math.vec4(col, clear)


@ti.data_oriented
class Woodland:
    def __init__(self, mesh):
        def vector(data, dtype=ti.f32):
            arr = np.asarray(data, dtype=np.float32 if dtype == ti.f32 else np.int32)
            field = ti.Vector.field(3, dtype, shape=len(arr))
            field.from_numpy(arr)
            return field

        self.base = vector(mesh.vertices)
        self.normal = vector(mesh.normals)
        self.color = vector(mesh.colors)
        self.tri = vector(mesh.faces, ti.i32)
        if len(mesh.faces) >= FACE_MASK:
            raise ValueError("Mesh exceeds the visibility buffer index range")
        self.mat = ti.field(ti.i32, len(mesh.vertices))
        self.mat.from_numpy(np.array(mesh.materials, np.int32))
        self.wind = WindField()
        self.bird_start = mesh.bird_start
        self.birds = BirdFlights(mesh.normals[self.bird_start :], mesh.wing_weights)
        self.owner = ti.field(ti.i32, len(mesh.vertices))
        self.owner.from_numpy(np.array(mesh.owners, np.int32))
        self.car_vertex, self.car_face = mesh.car_vertex, mesh.car_face
        self.vehicles = mesh.vehicles
        self.car_capacity = max(len(m[4]) for m in self.vehicles.values())
        self.vehicle_name = VEHICLES[0]
        self.tarp_start = mesh.tarp_start
        self.fabric = ti.Vector.field(3, ti.f32, (TARP_ROWS, TARP_COLS))
        self.fabric_v = ti.Vector.field(3, ti.f32, (TARP_ROWS, TARP_COLS))
        self.fabric_next = ti.Vector.field(3, ti.f32, (TARP_ROWS, TARP_COLS))
        self.fabric.from_numpy(
            np.asarray(
                mesh.vertices[
                    self.tarp_start : self.tarp_start + TARP_ROWS * TARP_COLS
                ],
                np.float32,
            ).reshape(TARP_ROWS, TARP_COLS, 3)
        )
        self.tarp_face = mesh.tarp_face
        self.tarp_faces = 2 * (TARP_ROWS - 1) * (TARP_COLS - 1)
        self.strip_low = ti.Vector.field(3, ti.f32, TARP_ROWS - 1)
        self.strip_high = ti.Vector.field(3, ti.f32, TARP_ROWS - 1)
        car_points = np.concatenate([m[0] for m in self.vehicles.values()])[:, (0, 2)]
        origin = car_points.min(axis=0) - COLLISION_CELL
        self.grid_origin = tuple(map(float, origin))
        self.grid_shape = tuple(
            map(int, np.ceil((car_points.max(axis=0) - origin) / COLLISION_CELL) + 1)
        )
        self.car_grids = {
            name: vehicle_collision_grid(m[0], m[4], origin, self.grid_shape)
            for name, m in self.vehicles.items()
        }
        self.grid_offsets = ti.field(ti.i32, len(self.car_grids[self.vehicle_name][0]))
        capacity = max(len(grid[1]) for grid in self.car_grids.values())
        self.grid_faces = ti.field(ti.i32, capacity)
        self.load_car_grid(self.vehicle_name)
        self.cloth_remainder = 0.0
        self.obstacles = ti.Vector.field(4, ti.f32, len(mesh.obstacles))
        self.obstacles.from_numpy(np.array(mesh.obstacles, np.float32))
        self.current = ti.Vector.field(3, ti.f32, FLOW_SHAPE)
        self.current.from_numpy(river_current(mesh.obstacles))
        self.root = vector(mesh.leaves)
        self.leaf_pos = vector(mesh.leaves)
        self.velocity = ti.Vector.field(3, ti.f32, len(mesh.leaves))
        self.phase = ti.field(
            ti.i32, len(mesh.leaves)
        )  # 0 attached, 1 flying, 2 afloat, 3 grounded
        self.support_face = ti.field(ti.i32, len(mesh.leaves))
        self.support_uv = ti.Vector.field(2, ti.f32, len(mesh.leaves))
        self.support_normal = ti.Vector.field(3, ti.f32, len(mesh.leaves))
        self.contact_time = ti.field(ti.f32, len(mesh.leaves))
        self.age = ti.field(ti.f32, len(mesh.leaves))
        self.world = ti.Vector.field(3, ti.f32, len(mesh.vertices))
        self.screen = ti.Vector.field(3, ti.f32, len(mesh.vertices))
        self.sun_uv = ti.Vector.field(3, ti.f32, len(mesh.vertices))
        self.opaque = ti.field(ti.u32, (W, H))
        self.glass = ti.field(ti.u32, (W, H))
        self.water = ti.field(ti.u32, (W, H))
        self.shadow = ti.field(ti.i32, (SHADOW, SHADOW))
        self.image = ti.Vector.field(3, ti.f32, (W, H))
        self.land = ti.Vector.field(3, ti.f32, (W, H))
        self.effects = ti.field(ti.i32, (W, H))
        self.eye = ti.Vector.field(3, ti.f32, ())
        self.right = ti.Vector.field(3, ti.f32, ())
        self.up = ti.Vector.field(3, ti.f32, ())
        self.look = ti.Vector.field(3, ti.f32, ())
        self.impacts = ti.Vector.field(3, ti.f32, 64)
        self.impact_count = ti.field(ti.i32, ())
        self.impacts.fill(-1000)
        self.sun = ti.Vector.field(3, ti.f32, ())
        self.light_dir = ti.Vector.field(3, ti.f32, ())
        self.light_right = ti.Vector.field(3, ti.f32, ())
        self.light_up = ti.Vector.field(3, ti.f32, ())
        self.direct = ti.Vector.field(3, ti.f32, ())
        self.ambient = ti.Vector.field(3, ti.f32, ())
        self.daylight = ti.field(ti.f32, ())
        self.meteor_head = ti.Vector.field(3, ti.f32, ())
        self.meteor_tail = ti.Vector.field(3, ti.f32, ())
        self.flash = ti.field(ti.f32, ())
        self.envmap = ti.Vector.field(4, ti.f32, (2048, 512))
        self.bake_sky()

    @ti.kernel
    def bake_sky(self):
        for i, j in self.envmap:
            angle = (i / 2048.0 - 0.5) * 2.0 * math.pi
            y = (j / 511.0) * 2.0 - 1.0
            radius = ti.sqrt(max(0.0, 1.0 - y * y))
            self.envmap[i, j] = sky(
                V3(radius * ti.sin(angle), y, radius * ti.cos(angle))
            )

    @ti.kernel
    def lighting(self, phase: ti.f32, seconds: ti.f32):
        angle = (phase - 0.25) * 2.0 * math.pi
        # Two orthogonal orbital axes keep sunrise and sunset on opposite horizons.
        sun = V3(0.34, 0.0, 0.94043) * ti.cos(angle) + V3(
            -0.42057, 0.89443, 0.15205
        ) * ti.sin(angle)
        sun = sun.normalized()
        self.sun[None] = sun
        direction = sun if sun.y >= 0.0 else -sun
        self.light_dir[None] = direction
        right = direction.cross(V3(0.0, 1.0, 0.0)).normalized()
        self.light_right[None], self.light_up[None] = right, right.cross(direction)
        day = ti.math.smoothstep(-0.16, 0.28, sun.y)
        self.daylight[None] = day
        solar = ti.math.smoothstep(-0.015, 0.30, sun.y)
        lunar = ti.math.smoothstep(0.015, 0.38, -sun.y)
        self.direct[None] = solar * ti.math.mix(
            V3(1.08, 0.40, 0.15),
            V3(0.86, 0.77, 0.60),
            ti.math.smoothstep(0.05, 0.64, sun.y),
        ) + lunar * V3(0.12, 0.16, 0.25)
        self.ambient[None] = ti.math.mix(
            V3(0.055, 0.073, 0.112), V3(0.56, 0.65, 0.68), day
        )
        # Real seconds keep the streak brief even when the day runs at maximum speed.
        slot = ti.floor(seconds / 10.0)
        seed = hash3(V3(slot, 19, 7))
        age = (seconds - slot * 10.0 - (1.0 + 2.8 * seed)) / 1.18
        start = V3(0.18 + 0.19 * seed, 0.181 + 0.020 * seed, -1.0).normalized()
        velocity = V3(-0.36 - 0.12 * seed, -0.068, 0.0)
        self.meteor_head[None] = (start + velocity * saturate(age)).normalized()
        self.meteor_tail[None] = (start + velocity * saturate(age - 0.33)).normalized()
        self.flash[None] = ti.sin(math.pi * saturate(age)) ** 2 * ti.math.smoothstep(
            0.08, 0.26, -sun.y
        )

    @ti.func
    def backdrop(self, d):
        u = (ti.atan2(d.x, d.z) / (2.0 * math.pi) + 0.5) * 2048.0
        v = saturate(0.5 + 0.5 * d.y) * 511.0
        i, j = int(u) % 2048, int(v)
        ni, nj = (i + 1) % 2048, min(j + 1, 511)
        base = ti.math.mix(
            ti.math.mix(self.envmap[i, j], self.envmap[ni, j], ti.math.fract(u)),
            ti.math.mix(self.envmap[i, nj], self.envmap[ni, nj], ti.math.fract(u)),
            ti.math.fract(v),
        )

        sun = self.sun[None]
        day = self.daylight[None]
        col = base.xyz * ti.math.mix(V3(0.035, 0.052, 0.10), V3(1.0), day)
        facing = max(0.0, d.dot(sun))
        dusk = ti.exp(-22.0 * sun.y * sun.y) * ti.exp(-3.0 * abs(d.y))
        col += (
            dusk
            * (0.18 + 0.82 * facing**5)
            * V3(0.70, 0.245, 0.075)
            * (0.25 + 0.75 * base.w)
        )
        col += (
            base.w
            * ti.math.smoothstep(-0.025, 0.03, sun.y)
            * V3(1.0, 0.83, 0.51)
            * (0.36 * facing**48 + ti.math.smoothstep(0.99982, 0.99996, facing))
        )
        moon = max(0.0, -d.dot(sun))
        col += (
            base.w
            * (1.0 - day)
            * V3(0.59, 0.72, 0.90)
            * (0.09 * moon**95 + ti.math.smoothstep(0.99985, 0.99997, moon))
        )
        if day < 0.99 and base.w > 0.01:
            uv = ti.math.vec2(u * 0.25, v * 0.65)
            tile = ti.floor(uv)
            star = hash3(V3(tile, 23.0))
            offset = (
                ti.math.vec2(hash3(V3(tile, 79.0)), hash3(V3(tile, 97.0))) * 0.64 + 0.18
            )
            dist = (ti.math.fract(uv) - offset).norm()
            col += (
                base.w
                * (1.0 - day)
                * saturate((star - 0.977) * 45.0)
                * ti.exp(-70.0 * dist**2)
                * V3(0.68, 0.76, 0.88)
            )
            if self.flash[None] > 0.001:
                head, tail = self.meteor_head[None], self.meteor_tail[None]
                trail = head - tail
                along = saturate((d - tail).dot(trail) / (trail.norm_sqr() + 1.0e-8))
                ray = (tail + along * trail).normalized()
                sep = (d - ray).norm_sqr()
                col += (
                    base.w
                    * self.flash[None]
                    * V3(0.72, 0.87, 1.0)
                    * (0.1 + 0.9 * along)
                    * (1.6 * ti.exp(-145000.0 * sep) + 0.28 * ti.exp(-7500.0 * sep))
                )
        return col

    def camera(self, yaw, elevation, radius):
        target = np.array([-1.90, 3.48, -0.4])
        horizontal = np.array([math.sin(yaw), 0.0, math.cos(yaw)])

        def orbit(angle):
            eye = target + radius * math.cos(angle) * horizontal
            eye[1] += radius * math.sin(angle)
            return eye

        def above_surface(eye):
            x, y, z = eye
            return y >= max(terrain(x, z), level(z)) + 0.22

        elevation = min(elevation, math.radians(89.5))
        elevation = max(elevation, -math.pi / 2)
        eye = orbit(elevation)
        if not above_surface(eye):
            # Find the lowest safe pitch on this orbit without changing zoom distance.
            low, high = elevation, math.radians(15.0)
            for _ in range(12):
                mid = (low + high) * 0.5
                if above_surface(orbit(mid)):
                    high = mid
                else:
                    low = mid
            elevation = high
            eye = orbit(elevation)
        forward = unit(target - eye)
        right = unit(np.cross(forward, [0, 1, 0]))
        self.eye[None], self.look[None] = eye, forward
        self.camera_eye, self.camera_forward = eye, forward
        self.right[None], self.up[None] = right, np.cross(right, forward)
        return elevation

    @ti.func
    def project(self, p):
        delta = p - self.eye[None]
        z = delta.dot(self.look[None])
        k = FOCAL / ti.max(0.05, z)
        return V3(
            W * 0.5 + k * delta.dot(self.right[None]),
            H * 0.5 + k * delta.dot(self.up[None]),
            z,
        )

    @ti.func
    def sun_project(self, p):
        return V3(
            SHADOW * 0.5 + SHADOW / 19.0 * p.dot(self.light_right[None]),
            SHADOW * 0.5 + SHADOW / 19.0 * p.dot(self.light_up[None]),
            18.0 - p.dot(self.light_dir[None]),
        )

    @ti.func
    def current_at(self, x, z):
        uv = ti.math.clamp(
            (ti.math.vec2(x, z) - ti.math.vec2(*FLOW_ORIGIN)) / FLOW_STEP,
            0.0,
            ti.math.vec2(FLOW_SHAPE[0] - 1.001, FLOW_SHAPE[1] - 1.001),
        )
        cell = ti.cast(uv, ti.i32)
        f = uv - cell
        return ti.math.mix(
            ti.math.mix(
                self.current[cell], self.current[cell + ti.Vector([1, 0])], f.x
            ),
            ti.math.mix(
                self.current[cell + ti.Vector([0, 1])], self.current[cell + 1], f.x
            ),
            f.y,
        )

    @ti.func
    def clear_rocks(self, point):
        for j in range(self.obstacles.shape[0]):
            rock = self.obstacles[j]
            scaled = (point - rock.xy) / rock.zw
            if scaled.norm_sqr() < 1.0:
                # Keep a floating leaf on the free surface, including a direct upstream hit.
                if abs(scaled.x) < 0.06:
                    scaled.x = 0.06
                point = rock.xy + scaled.normalized() * rock.zw
        return point

    @ti.kernel
    def upload_vehicle(
        self,
        verts: ti.types.ndarray(),
        normals: ti.types.ndarray(),
        colors: ti.types.ndarray(),
        mats: ti.types.ndarray(),
        faces: ti.types.ndarray(),
    ):
        for i in range(verts.shape[0]):
            k = self.car_vertex + i
            for c in ti.static(range(3)):
                self.base[k][c] = verts[i, c]
                self.normal[k][c] = normals[i, c]
                self.color[k][c] = colors[i, c]
            self.mat[k] = mats[i]
        for i in range(self.car_capacity):
            face = ti.Vector([self.car_vertex] * 3)
            if i < faces.shape[0]:
                for c in ti.static(range(3)):
                    face[c] += faces[i, c]
            self.tri[self.car_face + i] = face

    def load_car_grid(self, name):
        offsets, faces = self.car_grids[name]
        self.grid_offsets.from_numpy(offsets)
        self.grid_faces.from_numpy(
            np.pad(faces, (0, self.grid_faces.shape[0] - len(faces)))
        )

    @ti.kernel
    def fabric_bounds(self):
        for row in self.strip_low:
            low = high = self.fabric[row, 0]
            for j in range(TARP_COLS):
                low = ti.min(low, self.fabric[row, j], self.fabric[row + 1, j])
                high = ti.max(high, self.fabric[row, j], self.fabric[row + 1, j])
            self.strip_low[row], self.strip_high[row] = low, high

    @ti.func
    def collider_triangle(self, face):
        ids = self.tri[face]
        a, b, c = self.base[ids.x], self.base[ids.y], self.base[ids.z]
        if self.tarp_face <= face < self.tarp_face + self.tarp_faces:
            idx = ids - self.tarp_start
            a = self.fabric[idx.x // TARP_COLS, idx.x % TARP_COLS]
            b = self.fabric[idx.y // TARP_COLS, idx.y % TARP_COLS]
            c = self.fabric[idx.z // TARP_COLS, idx.z % TARP_COLS]
        return a, b, c

    @ti.func
    def intersect_leaf(self, start, delta, face, best):
        # Two-sided swept point / triangle test. Keep the first hit along the segment.
        a, b, c = self.collider_triangle(face)
        e, f = b - a, c - a
        h = delta.cross(f)
        det = e.dot(h)
        if abs(det) > 1.0e-12:
            q = start - a
            u = q.dot(h) / det
            r = q.cross(e)
            v = delta.dot(r) / det
            t = f.dot(r) / det
            if (
                u >= -1.0e-5
                and v >= -1.0e-5
                and u + v <= 1.00001
                and 0.0 <= t <= 1.0
                and t < best.x
            ):
                best = ti.math.vec4(t, float(face), u, v)
        return best

    @ti.func
    def trace_leaf(self, start, end, include_tarp):
        best = ti.math.vec4(2.0, -1.0, 0.0, 0.0)
        delta = end - start
        low, high = ti.min(start, end) - 0.0001, ti.max(start, end) + 0.0001
        if include_tarp:
            for row in range(TARP_ROWS - 1):
                if (low <= self.strip_high[row]).all() and (
                    high >= self.strip_low[row]
                ).all():
                    first = self.tarp_face + row * 2 * (TARP_COLS - 1)
                    for j in range(2 * (TARP_COLS - 1)):
                        best = self.intersect_leaf(start, delta, first + j, best)
        origin = ti.math.vec2(*self.grid_origin)
        lo = ti.max(0, ti.cast(ti.floor((low.xz - origin) / COLLISION_CELL), ti.i32))
        hi = ti.min(
            ti.Vector([self.grid_shape[0] - 1, self.grid_shape[1] - 1]),
            ti.cast(ti.floor((high.xz - origin) / COLLISION_CELL), ti.i32),
        )
        for x in range(lo.x, hi.x + 1):
            for z in range(lo.y, hi.y + 1):
                cell = x * self.grid_shape[1] + z
                for j in range(self.grid_offsets[cell], self.grid_offsets[cell + 1]):
                    best = self.intersect_leaf(
                        start, delta, self.car_face + self.grid_faces[j], best
                    )
        return best

    @ti.func
    def accept_contact(self, i, hit, direction):
        face = int(hit.y)
        a, b, c = self.collider_triangle(face)
        n = (b - a).cross(c - a).normalized(1.0e-10)
        if n.dot(direction) > 0.0:
            n = -n
        self.support_face[i], self.support_uv[i], self.support_normal[i] = (
            face,
            hit.zw,
            n,
        )
        point = a + (b - a) * hit.z + (c - a) * hit.w + n * LEAF_GAP
        self.phase[i] = (
            ON_TARP
            if self.tarp_face <= face < self.tarp_face + self.tarp_faces
            else ON_CAR
        )
        if n.y < 0.22:
            # A tire or vertical door deflects the leaf; gravity keeps it falling.
            self.phase[i] = 1
        v = self.velocity[i]
        self.velocity[i] = v - min(0.0, v.dot(n)) * n
        return point

    @ti.kernel
    def replace_car_contacts(self):
        for i in self.phase:
            if self.phase[i] == ON_CAR:
                p = self.leaf_pos[i]
                hit = self.trace_leaf(
                    V3(p.x, p.y + 3.0, p.z), V3(p.x, p.y - 0.03, p.z), False
                )
                self.phase[i] = 1
                if hit.y >= 0.0:
                    self.leaf_pos[i] = self.accept_contact(i, hit, V3(0.0, -1.0, 0.0))
                self.velocity[i] = V3(0.0)

    def select_vehicle(self, name):
        if name != self.vehicle_name:
            self.upload_vehicle(*self.vehicles[name])
            self.load_car_grid(name)
            self.replace_car_contacts()
            self.vehicle_name = name

    @ti.kernel
    def cloth_step(self, t: ti.f32, dt: ti.f32):
        for i, j in self.fabric:
            p = self.fabric[i, j]
            fixed = (i == 0 or i == TARP_ROWS - 1) and (
                j == 0 or j == TARP_COLS // 2 or j == TARP_COLS - 1
            )
            if not fixed:
                rest = self.base[self.tarp_start + i * TARP_COLS + j]
                # Structural, diagonal shear and two-hop bending springs.
                force = V3(0.0, -1.4, 0.0)
                air = self.wind.at(p)
                u = (
                    self.fabric[min(i + 1, TARP_ROWS - 1), j]
                    - self.fabric[max(i - 1, 0), j]
                )
                v = (
                    self.fabric[i, min(j + 1, TARP_COLS - 1)]
                    - self.fabric[i, max(j - 1, 0)]
                )
                normal = v.cross(u).normalized(1.0e-8)
                pressure = air.dot(normal)
                force += 0.58 * air + 0.86 * pressure * abs(pressure) * normal
                for di, dj in ti.static(
                    (
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                        (-1, -1),
                        (1, 1),
                        (-1, 1),
                        (1, -1),
                        (-2, 0),
                        (2, 0),
                        (0, -2),
                        (0, 2),
                    )
                ):
                    a, b = i + di, j + dj
                    if 0 <= a < TARP_ROWS and 0 <= b < TARP_COLS:
                        delta = self.fabric[a, b] - p
                        r = self.base[self.tarp_start + a * TARP_COLS + b] - rest
                        length = delta.norm(1.0e-9)
                        stiffness = 1350.0 if abs(di) + abs(dj) == 1 else 480.0
                        force += (
                            stiffness * (length - 0.982 * r.norm()) * delta / length
                        )
                self.fabric_v[i, j] = (self.fabric_v[i, j] + dt * force) * ti.exp(
                    -3.8 * dt
                )
                p += dt * self.fabric_v[i, j]
            self.fabric_next[i, j] = p
        for i, j in self.fabric:
            self.fabric[i, j] = self.fabric_next[i, j]

    def physics(self, t, dt):
        self.wind.update(t)
        step = 1 / 120.0
        self.cloth_remainder += dt
        while self.cloth_remainder + 1.0e-10 >= step:
            self.cloth_remainder -= step
            self.cloth_step(t - self.cloth_remainder, step)
        self.fabric_bounds()
        self.leaf_physics(t, dt)

    @ti.kernel
    def leaf_physics(self, t: ti.f32, dt: ti.f32):
        for i in self.phase:
            p = self.leaf_pos[i]
            s = self.phase[i]
            air = self.wind.at(p)
            w = air.norm()
            breeze = air / max(0.0001, w)
            camp_twigs = saturate((-p.x - 1.8) * 0.64) * ti.exp(
                -0.035 * (p.z + 0.7) ** 2
            )
            if s == 0:
                # Prefer some stream-facing twigs so that water catches leaves regularly.
                probability = (
                    0.000055
                    + (
                        0.00029
                        + 0.0035 * camp_twigs
                        + 0.0024 * saturate((p.x + 1.0) * 0.9)
                    )
                    * w
                    * w
                )
                if ti.random() < probability * dt:
                    self.phase[i] = 1
                    self.leaf_pos[i] = self.root[i] + sway(self.root[i], t, air)
                    self.velocity[i] = air * 1.25 + V3(0.0, 0.04, 0.03)
            else:
                self.age[i] += dt
                if s == 1:
                    v = self.velocity[i]
                    a = t * 3.6 + i * 0.73
                    target = V3(
                        1.12 * air.x + 0.54 * ti.sin(a),
                        -0.79 + 0.18 * ti.cos(a * 1.3),
                        1.12 * air.z + 0.40 * ti.cos(a),
                    )
                    v += (target - v) * ti.min(1.0, dt * 2.2)
                    old = p
                    p += v * dt
                    self.velocity[i] = v
                    cast_start = old + V3(0.0, 0.003, 0.0)
                    cast_end = p - V3(0.0, LEAF_GAP, 0.0)
                    hit = self.trace_leaf(cast_start, cast_end, True)
                    if hit.y >= 0.0:
                        p = self.accept_contact(i, hit, cast_end - cast_start)
                        self.contact_time[i] = 0.0
                    elif p.y <= ti.max(
                        surface(p.z) + 0.022, ground_y(p.x, p.z) + 0.016
                    ):
                        if ground_y(p.x, p.z) < surface(p.z):
                            self.phase[i] = 2
                            idx = ti.atomic_add(self.impact_count[None], 1) % 64
                            self.impacts[idx] = V3(p.x, p.z, t)
                        else:
                            self.phase[i] = 3
                            p.y = ground_y(p.x, p.z) + 0.016
                elif s == ON_TARP or s == ON_CAR:
                    self.contact_time[i] += dt
                    a, b, c = self.collider_triangle(self.support_face[i])
                    uv = self.support_uv[i]
                    n = (b - a).cross(c - a).normalized(1.0e-10)
                    if n.y < 0.0:
                        n = -n
                    p = a + (b - a) * uv.x + (c - a) * uv.y + n * LEAF_GAP
                    self.support_normal[i] = n
                    gravity = V3(0.0, -2.8, 0.0)
                    force = gravity + 1.9 * air
                    tangent = force - n.dot(force) * n
                    # Cloth grips more strongly than smooth paint or glass.
                    friction = 1.15 if s == ON_TARP else 0.58
                    accel = tangent * max(
                        0.0, 1.0 - friction / max(0.001, tangent.norm())
                    )
                    v = self.velocity[i]
                    v = (v - n * v.dot(n)) * ti.exp(-5.0 * dt) + accel * dt
                    self.velocity[i] = v
                    if (
                        w > 0.83 + 0.18 * ti.sin(i * 0.73)
                        and self.contact_time[i] > 0.8
                    ):
                        self.phase[i] = 1
                        self.velocity[i] = (
                            v + 0.93 * breeze + V3(0.0, 0.50, 0.0) + 0.36 * n
                        )
                        p += n * 0.025
                    elif v.norm_sqr() > 1.0e-6:
                        ahead = p - n * LEAF_GAP + dt * v
                        start = ahead + V3(0.0, 0.032, 0.0)
                        end = ahead - V3(0.0, 0.050, 0.0)
                        hit = self.trace_leaf(start, end, True)
                        if hit.y >= 0.0:
                            p = self.accept_contact(i, hit, end - start)
                        else:
                            p = ahead + n * LEAF_GAP
                            self.phase[i] = 1
                elif s == 2:
                    local = self.current_at(p.x, p.z)
                    advected = self.clear_rocks(p.xz + dt * local.xy)
                    offset = (advected.x - centerline(advected.y)) / breadth(advected.y)
                    p.x = centerline(advected.y) + breadth(advected.y) * ti.math.clamp(
                        offset, -1.05, 1.05
                    )
                    p.z = advected.y
                    p.y = surface(p.z) + 0.029 + 0.011 * ti.sin(t * 4.0 + i)
                self.leaf_pos[i] = p
                if p.z > 15.0 or self.age[i] > 40.0:
                    self.phase[i], self.age[i] = 0, 0.0
                    self.leaf_pos[i] = self.root[i]

    @ti.kernel
    def geometry(self, t: ti.f32):
        for i in self.base:
            p = self.base[i]
            m = self.mat[i]
            if m >= BIRD:
                visible, p, n = self.birds.pose(
                    i - self.bird_start, self.owner[i], m - BIRD, t, p
                )
                if not visible:
                    self.screen[i] = V3(0.0, 0.0, -1.0)
                    self.sun_uv[i] = V3(0.0, 0.0, -1.0)
                    continue
                self.normal[i] = n
            air = V3(0.0)
            if m == BARK or m == LEAF:
                air = self.wind.at(p)
                p += sway(p, t, air)
            if m == LEAF:
                k = self.owner[i]
                off = self.base[i] - self.root[k]
                p.y += (
                    off.norm()
                    * (0.08 + 0.26 * air.norm())
                    * ti.sin(t * 5.2 + self.root[k].x * 5.0 + k * 0.08)
                )
                if self.phase[k] != 0:
                    a = self.age[k] * 3.4 + k
                    if self.phase[k] != 1:
                        a = 0.36 * t + k if self.phase[k] == 2 else k
                        off.y *= 0.10
                    p = self.leaf_pos[k] + V3(
                        off.x * ti.cos(a) - off.z * ti.sin(a),
                        off.y,
                        off.z * ti.cos(a) + off.x * ti.sin(a),
                    )
                    if self.phase[k] == ON_TARP or self.phase[k] == ON_CAR:
                        n = self.support_normal[k]
                        azimuth = V3(ti.cos(a), 0.0, ti.sin(a))
                        tangent = (azimuth - n * n.dot(azimuth)).normalized(1.0e-7)
                        p = (
                            self.leaf_pos[k]
                            + tangent * off.x
                            + tangent.cross(n) * off.z
                            + n * off.y
                        )
            elif m == CANVAS:
                idx = i - self.tarp_start
                row, col = idx // TARP_COLS, idx % TARP_COLS
                p = self.fabric[row, col]
                tangent = (
                    self.fabric[min(row + 1, TARP_ROWS - 1), col]
                    - self.fabric[max(row - 1, 0), col]
                )
                cross = (
                    self.fabric[row, min(col + 1, TARP_COLS - 1)]
                    - self.fabric[row, max(col - 1, 0)]
                )
                self.normal[i] = cross.cross(tangent).normalized(1.0e-8)
            elif m == GRASS:
                p += (
                    self.wind.at(p)
                    * saturate((p.y - ground_y(p.x, p.z)) * 5.0)
                    * 0.075
                    * (0.72 + 0.28 * ti.sin(t * 3.0 + p.z))
                )
            self.world[i] = p
            self.screen[i] = self.project(p)
            self.sun_uv[i] = self.sun_project(p)

    @ti.func
    def cross2(self, a, b):
        return a.x * b.y - a.y * b.x

    @ti.func
    def weights(self, q, a, b, c):
        area = self.cross2(b - a, c - a)
        inv = 1.0 / (area if abs(area) > 1e-8 else 1e-8)
        v = self.cross2(q - a, c - a) * inv
        w = self.cross2(b - a, q - a) * inv
        return V3(1.0 - v - w, v, w)

    @ti.kernel
    def raster(self, shadow_pass: ti.template()):
        for i in self.tri:
            ids = self.tri[i]
            a, b, c = self.screen[ids.x], self.screen[ids.y], self.screen[ids.z]
            m = self.mat[ids.x]
            wid, hei = W, H
            if ti.static(shadow_pass):
                a, b, c = self.sun_uv[ids.x], self.sun_uv[ids.y], self.sun_uv[ids.z]
                wid, hei = SHADOW, SHADOW
            if (
                ids.x != ids.y
                and min(a.z, b.z, c.z) > 0.12
                and not (ti.static(shadow_pass) and (m == WATER or m == GLASS))
            ):
                lo = ti.max(ti.cast(ti.floor(ti.min(a.xy, b.xy, c.xy)), ti.i32), 0)
                hi = ti.min(
                    ti.cast(ti.ceil(ti.max(a.xy, b.xy, c.xy)), ti.i32),
                    ti.Vector([wid - 1, hei - 1]),
                )
                for x, y in ti.ndrange((lo.x, hi.x + 1), (lo.y, hi.y + 1)):
                    bary = self.weights(
                        ti.math.vec2(x + 0.5, y + 0.5), a.xy, b.xy, c.xy
                    )
                    if bary.min() >= 0.0:
                        if ti.static(shadow_pass):
                            depth = bary.dot(V3(a.z, b.z, c.z))
                            ti.atomic_min(self.shadow[x, y], int(depth * 8192))
                        else:
                            iz = bary.dot(1.0 / V3(a.z, b.z, c.z))
                            # Monotonic logarithmic depth leaves 19 bits for triangle IDs.
                            code = ti.u32(
                                ti.min(
                                    8190.0,
                                    ti.max(0.0, ti.log(1.0 + 1.0 / iz) * DEPTH_SCALE),
                                )
                            )
                            key = (code << FACE_BITS) | ti.u32(i)
                            if m == WATER:
                                ti.atomic_min(self.water[x, y], key)
                            elif m == GLASS:
                                ti.atomic_min(self.glass[x, y], key)
                            else:
                                ti.atomic_min(self.opaque[x, y], key)

    @ti.func
    def sample_tri(self, key, xy):
        ids = self.tri[int(key & FACE_MASK)]
        a, b, c = self.screen[ids.x], self.screen[ids.y], self.screen[ids.z]
        w = self.weights(xy, a.xy, b.xy, c.xy) / V3(a.z, b.z, c.z)
        w /= w.sum()
        return ids, w

    @ti.func
    def interp(self, field: ti.template(), ids, w):
        return field[ids.x] * w.x + field[ids.y] * w.y + field[ids.z] * w.z

    @ti.func
    def sunlight(self, p):
        q = self.sun_project(p)
        light = 0.0
        for x, y in ti.static(ti.ndrange(2, 2)):
            uv = ti.cast(q.xy + ti.math.vec2(x - 0.5, y - 0.5), ti.i32)
            vis = 1.0
            if uv.min() >= 0 and uv.max() < SHADOW:
                vis = saturate((self.shadow[uv] / 8192.0 - q.z + 0.045) * 75.0 + 0.5)
            light += 0.25 * vis
        return light

    @ti.func
    def solid(self, ids, w, p, t):
        m = self.mat[ids.x]
        c = self.interp(self.color, ids, w)
        n = self.interp(self.normal, ids, w).normalized(1e-6)
        if m == LEAF:
            leaf = self.owner[ids.x]
            if self.phase[leaf] == ON_TARP or self.phase[leaf] == ON_CAR:
                n = self.support_normal[leaf]
        patch = noise(p * 3.0)
        if m == GROUND:
            bank = saturate((abs(p.x - centerline(p.z)) - breadth(p.z) - 0.14) * 3.0)
            c = ti.math.mix(
                V3(0.29, 0.245, 0.16),
                V3(0.32, 0.38, 0.19),
                bank * (0.34 + 0.66 * patch),
            )
            c *= 0.61 + 0.44 * patch + 0.28 * noise(p * 29.0)
        elif m == ROCK:
            c *= 0.69 + 0.41 * noise(p * 17.0) + 0.12 * noise(p * 85.0)
            c *= 0.70 + 0.30 * saturate((p.y - surface(p.z)) / 0.2)
        elif m == BARK or m == CHAR:
            grain = noise(p * V3(27, 3.5, 27))
            c *= 0.62 + 0.54 * grain + 0.16 * patch
        if m == TENT_FABRIC or m == CANVAS:
            c *= 0.94 + 0.07 * noise(p * 32.0)
        light = self.sunlight(p + n * 0.013)
        diffuse = max(0.0, n.dot(self.light_dir[None]))
        if m == LEAF or m == GRASS or m == CANVAS:
            diffuse = 0.29 + 0.71 * abs(n.dot(self.light_dir[None]))
        lighting = self.ambient[None] + light * diffuse * self.direct[None]
        lighting += (
            self.flash[None]
            * V3(0.82, 0.96, 1.20)
            * (0.26 + 0.74 * max(0.0, n.dot(self.meteor_head[None])))
        )
        fire = V3(FIRE_X, FIRE_Y + 0.58, FIRE_Z)
        delta = p - fire
        # Soft local shadow behind the trunk as seen from the campfire.
        trunk = V3(TREE[0], TREE[1], TREE[2])
        along = saturate(
            (trunk - fire).xz.dot(delta.xz) / (delta.xz.norm_sqr() + 0.0001)
        )
        sample = fire + along * delta
        occlusion = ti.math.smoothstep(
            0.19 * MAIN_TREE_SCALE, 0.44 * MAIN_TREE_SCALE, (sample - trunk).xz.norm()
        )
        if sample.y > trunk.y + 2.65 * MAIN_TREE_SCALE or along > 0.995:
            occlusion = 1.0
        incidence = 0.24 + 0.76 * max(0.0, -n.dot(delta.normalized(1.0e-5)))
        flicker = 0.88 + 0.08 * ti.sin(13.0 * t) + 0.04 * ti.sin(19.4 * t)
        lighting += (
            V3(2.95, 1.21, 0.33)
            * flicker
            * incidence
            * occlusion
            / (1.0 + 0.58 * delta.norm_sqr())
        )
        c *= lighting
        if m == GLOSS:
            toward_eye = (self.eye[None] - p).normalized()
            half_vector = (toward_eye + self.light_dir[None]).normalized(1.0e-6)
            c += 0.57 * self.direct[None] * light * saturate(n.dot(half_vector)) ** 54
        return c

    @ti.func
    def sight(self, i, j):
        return (
            self.look[None]
            + self.right[None] * ((i + 0.5 - W * 0.5) / FOCAL)
            + self.up[None] * ((j + 0.5 - H * 0.5) / FOCAL)
        ).normalized()

    @ti.kernel
    def land_pass(self, t: ti.f32):
        for i, j in self.image:
            key = self.opaque[i, j]
            d = self.sight(i, j)
            col = self.backdrop(d)
            if key != ti.u32(EMPTY):
                ids, w = self.sample_tri(key, ti.math.vec2(i + 0.5, j + 0.5))
                p = self.interp(self.world, ids, w)
                fog = 1.0 - ti.exp(-0.016 * (p - self.eye[None]).norm())
                col = ti.math.mix(
                    self.solid(ids, w, p, t),
                    V3(0.53, 0.59, 0.53)
                    * (self.ambient[None] + 0.45 * self.direct[None]),
                    min(0.96, fog * 0.94),
                )
            self.land[i, j] = col

    @ti.func
    def water_light(self):
        return (
            self.ambient[None]
            + 0.52 * self.direct[None]
            + self.flash[None] * V3(0.68, 0.84, 1.0)
        )

    @ti.func
    def creek(self, p, d, t, i, j):
        z = p.z
        local = self.current_at(p.x, z)
        flow = z - 0.77 * t
        slope = -0.016 - 2.06 * (1.0 - ti.tanh((z - 1.38) / 0.17) ** 2)
        agitation = ti.exp(-(((z - 1.78) / 0.43) ** 2))
        nx = 0.052 * ti.sin(14.0 * p.x + 4.0 * flow) + 0.039 * ti.cos(
            23.0 * p.x - 8.0 * flow
        )
        nz = 0.080 * ti.sin(12.0 * flow + 3.0 * p.x) + 0.035 * ti.sin(
            22.0 * flow - 7.0 * p.x
        )
        # Crossfade two advected samples to bend moving wave crests around obstacles
        # without accumulating phase distortion in a spatially varying velocity field.
        ripple = ti.math.vec2(0.0)
        grain = 0.0
        for k in ti.static(range(2)):
            phase = ti.math.fract(0.65 * t + 0.5 * k)
            uv = p.xz - local.xy * phase / 0.65
            weight = 1.0 - abs(2.0 * phase - 1.0)
            ripple += weight * ti.math.vec2(
                ti.sin(15.0 * uv.x + 8.0 * uv.y), ti.cos(19.0 * uv.y - 5.0 * uv.x)
            )
            grain += weight * noise(V3(18.0 * uv.x, 12.0 * uv.y, 0.37 * t))
        nx += (0.028 + 0.15 * local.z) * ripple.x
        nz += (0.032 + 0.18 * local.z) * ripple.y
        # A ring travels out from each recent contact between a leaf and the water.
        for k in range(8):
            slot = (self.impact_count[None] + 63 - k) % 64
            hit = self.impacts[slot]
            age = t - hit.z
            if 0.0 < age < 2.0:
                v = p.xz - hit.xy
                r = v.norm()
                amp = (
                    0.07
                    * ti.exp(-130.0 * (r - 0.45 * age) ** 2 - 1.8 * age)
                    * ti.sin(r * 38.0 - age * 17.0)
                )
                nx += amp * v.x / (r + 0.02)
                nz += amp * v.y / (r + 0.02)
        n = V3(nx, 1.0, nz - slope).normalized()
        r = d - 2.0 * d.dot(n) * n
        reflection = self.backdrop(r)
        # Screen-space reflections use the same shaded tree, stones and banks.
        for step in range(1, 19):
            q = p + r * (0.09 * step + 0.021 * step * step)
            uv = self.project(q)
            a, b = int(uv.x), int(uv.y)
            if 0 <= a < W and 0 <= b < H:
                key = self.opaque[a, b]
                if key != ti.u32(EMPTY):
                    dep = ti.exp(float(key >> FACE_BITS) / DEPTH_SCALE) - 1.0
                    if 0.0 < uv.z - dep < 0.16 + 0.055 * step:
                        reflection = self.land[a, b]
                        break
            else:
                break
        fresnel = 0.065 + 0.84 * ti.pow(1.0 - saturate(-d.dot(n)), 4.0)
        distortion = ti.cast(ti.math.vec2(nx, nz) * 10.0, ti.i32)
        uv = ti.min(
            ti.max(ti.Vector([i, j]) + distortion, 0), ti.Vector([W - 1, H - 1])
        )
        bed = self.land[uv]
        deep = saturate((surface(z) - ground_y(p.x, z)) * 1.7)
        body = ti.math.mix(
            bed * V3(0.69, 0.85, 0.75),
            V3(0.092, 0.259, 0.235) * self.water_light(),
            deep * 0.79,
        )
        col = ti.math.mix(body, reflection, fresnel)
        light = self.sunlight(p)
        col += (
            self.direct[None]
            * ti.pow(saturate(r.dot(self.light_dir[None])), 115.0)
            * light
        )
        fleck = noise(V3(p.x * 15.0, flow * 10.0, t * 0.58))
        foam = agitation * saturate((fleck - 0.36) * 3.4) + 0.86 * local.z * saturate(
            (grain - 0.37) * 3.8
        )
        curtain = ti.exp(-(((z - 1.41) / 0.21) ** 2)) * (
            0.3 + 0.7 * noise(V3(p.x * 21.0, flow * 4.0, t * 0.8))
        )
        return ti.math.mix(
            col,
            V3(0.76, 0.84, 0.78) * self.water_light(),
            saturate(0.76 * foam + 0.54 * curtain),
        )

    @ti.func
    def fire_volume(self, o, d, limit, t, col):
        center = V3(FIRE_X, FIRE_Y, FIRE_Z)
        s = o - center
        inv = 1.0 / (d + V3(1.0e-7))
        air = self.wind.at_fire[None]
        drift_bound = 1.15 * air
        a = (V3(-0.84, 0.05, -0.76) + ti.min(drift_bound, 0.0) - s) * inv
        b = (V3(0.84, 2.30, 0.76) + ti.max(drift_bound, 0.0) - s) * inv
        start = max(0.0, ti.min(a, b).max())
        end = min(limit, ti.max(a, b).min())
        out = col
        if end > start:
            step = (end - start) / 24.0
            transmit = 1.0
            glow = V3(0.0)
            for k in range(24):
                q = s + d * (start + (k + 0.5) * step)
                h = q.y
                drift = air * 0.42 * h**1.20
                q.x -= drift.x + 0.13 * h * ti.sin(t * 5.0 - 4.0 * h)
                q.z -= drift.z + 0.08 * h * ti.cos(t * 4.0 - 6.0 * h)
                radius = q.xz.norm()
                eddy = noise(q * V3(7.0, 4.0, 7.0) - V3(0, t * 3.4, 0))
                flame = saturate(
                    (0.36 - 0.30 * h - radius + (eddy - 0.45) * 0.26) * 8.0
                ) * saturate((1.22 - h) * 5.0)
                heat = saturate(flame * (1.25 - 0.50 * h))
                smoke = (
                    saturate((0.12 + 0.13 * h - radius + (eddy - 0.48) * 0.32) * 3.0)
                    * saturate(h - 0.67)
                    * saturate(2.2 - h)
                )
                alpha = 1.0 - ti.exp(-(flame * 7.0 + smoke * 0.86) * step)
                hot = ti.math.mix(
                    V3(1.0, 0.22, 0.027), V3(1.0, 0.94, 0.56), heat * heat
                )
                c = ti.math.mix(
                    V3(0.41, 0.43, 0.40) * (0.25 + 0.75 * self.daylight[None]),
                    hot,
                    flame / (flame + 0.16 * smoke + 0.0001),
                )
                glow += transmit * alpha * c
                transmit *= 1.0 - alpha
            out = glow + transmit * col
        return out

    @ti.kernel
    def compose(self, t: ti.f32):
        for i, j in self.image:
            xy = ti.math.vec2(i + 0.5, j + 0.5)
            d = self.sight(i, j)
            col = self.land[i, j]
            limit = 1000.0
            opaque, water = self.opaque[i, j], self.water[i, j]
            key = min(opaque, water)
            if key != ti.u32(EMPTY):
                limit = (ti.exp(float(key >> FACE_BITS) / DEPTH_SCALE) - 1.0) / d.dot(
                    self.look[None]
                )
            if water < opaque:
                ids, w = self.sample_tri(water, xy)
                p = self.interp(self.world, ids, w)
                col = self.creek(p, d, t, i, j)
            glass = self.glass[i, j]
            if glass < key:
                ids, w = self.sample_tri(glass, xy)
                n = self.interp(self.normal, ids, w).normalized(1.0e-6)
                reflected = d - 2.0 * d.dot(n) * n
                fresnel = 0.16 + 0.64 * (1.0 - abs(d.dot(n))) ** 5
                col = ti.math.mix(
                    col * V3(0.72, 0.82, 0.83), self.backdrop(reflected), fresnel
                )
            self.image[i, j] = self.fire_volume(self.eye[None], d, limit, t, col)

    @ti.kernel
    def particles(self, t: ti.f32):
        for k in range(800):
            seed = float(k)
            v = V3(hash3(V3(seed, 7, 1)), hash3(V3(seed, 2, 5)), hash3(V3(13, seed, 4)))
            age = ti.math.fract(t * (1.0 + 0.58 * v.x) + v.z)
            p = V3(centerline(1.66) + (v.x - 0.5) * 1.96, surface(1.66) + 0.04, 1.66)
            p += V3(
                (v.y - 0.5) * 0.52 * age,
                (1.08 + 1.19 * v.z) * age - 3.95 * age * age,
                (0.32 + 0.69 * v.y) * age,
            )
            size = 0.008 + 0.011 * v.x
            if k >= 650:
                age = ti.math.fract(t * (0.32 + 0.19 * v.x) + v.z)
                p = V3(FIRE_X, FIRE_Y + 0.24, FIRE_Z) + V3(
                    (v.x - 0.5) * 0.35,
                    age * (0.98 + 1.07 * v.y),
                    0.21 * ti.sin(t * 1.6 + k) * age + (v.y - 0.5) * 0.31,
                )
                p += self.wind.at_fire[None] * 0.94 * age**1.5
                size = 0.006 + 0.006 * (1.0 - age)
            uv = self.project(p)
            if uv.z > 0.1 and (k >= 650 or p.y > surface(p.z)):
                r = max(0.60, size * FOCAL / uv.z)
                for x, y in ti.ndrange(
                    (int(uv.x - r), int(uv.x + r) + 1),
                    (int(uv.y - r), int(uv.y + r) + 1),
                ):
                    if 0 <= x < W and 0 <= y < H:
                        coverage = saturate(
                            r + 0.4 - (ti.math.vec2(x + 0.5, y + 0.5) - uv.xy).norm()
                        )
                        key = min(self.opaque[x, y], self.water[x, y])
                        if (
                            key == ti.u32(EMPTY)
                            or uv.z
                            < ti.exp(float(key >> FACE_BITS) / DEPTH_SCALE) - 0.995
                        ):
                            strength = coverage * (
                                0.54 if k < 650 else 0.88 * (1.0 - age)
                            )
                            packed = int(strength * 1023.0) * 1024 + k
                            ti.atomic_max(self.effects[x, y], packed)

    @ti.kernel
    def finish(self):
        for i, j in self.image:
            fx = self.effects[i, j]
            if fx > 0:
                c = V3(0.87, 0.92, 0.87) * self.water_light()
                if fx % 1024 >= 650:
                    c = V3(1.0, 0.58, 0.16)
                self.image[i, j] = ti.math.mix(
                    self.image[i, j], c, (fx // 1024) / 1023.0
                )

    def render(self, t, phase=None, sky_seconds=None):
        self.wind.update(t)
        self.lighting(
            (0.375 + t / DEFAULT_CYCLE) % 1 if phase is None else phase,
            t if sky_seconds is None else sky_seconds,
        )
        self.birds.schedule(t, self.camera_eye, self.camera_forward)
        self.geometry(t)
        self.opaque.fill(-1)
        self.glass.fill(-1)
        self.water.fill(-1)
        self.shadow.fill(2147483647)
        self.effects.fill(0)
        self.raster(True)
        self.raster(False)
        self.land_pass(t)
        self.compose(t)
        self.particles(t)
        self.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", metavar="PNG", help="render one frame without opening a window"
    )
    parser.add_argument(
        "--cycle",
        type=float,
        default=DEFAULT_CYCLE,
        metavar="SECONDS",
        help="real seconds per full day (minimum 30, default 300)",
    )
    parser.add_argument(
        "--hour", type=float, default=9.0, help="starting local hour [0, 24)"
    )
    parser.add_argument(
        "--vehicle",
        choices=VEHICLES,
        default=VEHICLES[0],
        help="parked car model (V switches in the window)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.cycle) or args.cycle < MIN_CYCLE:
        parser.error("--cycle must be at least 30 seconds and finite")
    if not 0 <= args.hour < 24:
        parser.error("--hour must be in [0, 24)")
    cycle, phase = args.cycle, args.hour / 24.0
    try:
        ti.init(arch=ti.cuda, enable_fallback=False)
    except RuntimeError:
        ti.init(arch=ti.vulkan, enable_fallback=False)
    grove = Woodland(Mesh().build())
    grove.select_vehicle(args.vehicle)
    yaw, elevation, radius = 0.14, 0.21, 14.35
    grove.camera(yaw, elevation, radius)
    if args.snapshot:
        from PIL import Image

        for k in range(180):
            grove.physics(k / 30.0, 1 / 30.0)
        grove.render(6.0, phase, 6.0)
        image = grove.image.to_numpy().transpose(1, 0, 2)[::-1]
        Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(
            args.snapshot
        )
        return
    gui = ti.GUI("Woodland Creek", res=(W, H))
    gui.fps_limit = None
    prev_cursor = None
    elapsed, frames, fps = 0.0, 0, 0.0
    sky_seconds = 0.0
    previous = sample = time.perf_counter()
    while gui.running:
        now = time.perf_counter()
        real_dt = now - previous
        previous = now
        phase = (phase + real_dt / cycle) % 1.0
        sky_seconds += real_dt
        for event in gui.get_events():
            if event.type == ti.GUI.PRESS and event.key == ti.GUI.UP:
                cycle = max(MIN_CYCLE, cycle / 2.0)
            elif event.type == ti.GUI.PRESS and event.key.lower() == "v":
                grove.select_vehicle(
                    VEHICLES[(VEHICLES.index(grove.vehicle_name) + 1) % len(VEHICLES)]
                )
            elif event.type == ti.GUI.PRESS and event.key == ti.GUI.DOWN:
                cycle = min(cycle * 2.0, float(np.finfo(float).max))
            if event.key in (ti.GUI.ESCAPE, ti.GUI.EXIT):
                return
            if event.key == ti.GUI.WHEEL:
                radius = np.clip(radius - 0.6 * np.sign(event.delta[1]), 8.8, 17.0)
        cursor = gui.get_cursor_pos()
        if gui.is_pressed(ti.GUI.RMB):
            if prev_cursor is not None:
                yaw = (yaw - (cursor[0] - prev_cursor[0]) * math.tau) % math.tau
                elevation -= (cursor[1] - prev_cursor[1]) * 2.0
            prev_cursor = cursor
        else:
            prev_cursor = None
        elevation = grove.camera(yaw, elevation, radius)
        dt = min(real_dt, 0.08)
        elapsed += dt
        grove.physics(elapsed, dt)
        grove.render(elapsed, phase, sky_seconds)
        gui.set_image(grove.image)
        minutes = int(phase * 1440)
        status = (
            f"{minutes // 60:02d}:{minutes % 60:02d}   |   {cycle:g} s/day   "
            f"Up: faster   Down: slower   |   V: {grove.vehicle_name}   |   {fps:.0f} FPS  {ti.cfg.arch.name.upper()}"
        )
        gui.text(status, (0.019, 0.966), 16, 0x12202B)
        gui.text(status, (0.018, 0.968), 16, 0xEEF2E6)
        gui.show()
        frames += 1
        end = time.perf_counter()
        if end - sample >= 0.6:
            fps, frames, sample = frames / (end - sample), 0, end


if __name__ == "__main__":
    main()
