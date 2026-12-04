"""World-space flybys for the woodland scene. Local bird coordinates face +Z."""

import math

import numpy as np
import taichi as ti

BIRD = 12  # three consecutive material IDs, one per species
MAX_FLOCK = 7
SWALLOW, CROW, GULL = range(3)
V3 = ti.math.vec3


def add_bird_meshes(mesh):
    start = len(mesh.vertices)
    wing_weights = []
    for slot in range(MAX_FLOCK):
        for species, span, color in (
            (SWALLOW, 0.42, (0.10, 0.15, 0.20)),
            (CROW, 0.98, (0.105, 0.115, 0.13)),
            (GULL, 1.35, (0.67, 0.70, 0.72)),
        ):

            def vertex(p, n, tint, wing=0.0):
                wing_weights.append(wing)
                return mesh.add(np.asarray(p) * span, n, tint, BIRD + species, slot)

            # Taper the body through breast, head and beak.
            rings = []
            for z, r, h in (
                (-0.22, 0.015, 0.0),
                (-0.09, 0.075, 0.0),
                (0.04, 0.078, 0.008),
                (0.14, 0.052, 0.038),
                (0.19, 0.034, 0.040),
                (0.25, 0.004, 0.025),
            ):
                ring = []
                for k in range(8):
                    a = k * math.tau / 8
                    n = (math.cos(a), math.sin(a), 0.0)
                    tint = np.asarray(color) * (0.72 + 0.26 * max(0.0, n[1]))
                    if species == SWALLOW and n[1] < -0.35:
                        tint = (0.61, 0.53, 0.45)
                    if z > 0.18:
                        tint = (
                            (0.48, 0.38, 0.17)
                            if species == GULL
                            else (0.10, 0.10, 0.09)
                        )
                    ring.append(vertex((r * n[0], h + r * 0.87 * n[1], z), n, tint))
                if rings:
                    for k in range(8):
                        mesh.quad(rings[-1][k - 1], rings[-1][k], ring[k], ring[k - 1])
                rings.append(ring)

            for sign in (-1, 1):

                def wing(x, y, z, tint):
                    return vertex(
                        (sign * x, y, z),
                        (0.0, 1.0, 0.0),
                        tint,
                        sign * min(1.0, x * 2.0),
                    )

                root = wing(0.032, 0.018, 0.095, color)
                heel = wing(0.044, 0.012, -0.13, color)
                wrist = wing(0.24, 0.047, 0.12 if species != CROW else 0.045, color)
                elbow = wing(
                    0.23, 0.019, -(0.10 if species == SWALLOW else 0.17), color
                )
                mesh.quad(root, wrist, elbow, heel)
                dark = np.asarray(color) * (0.34 if species == GULL else 0.78)
                if species == CROW:
                    for k in range(5):
                        f = k / 5
                        a = wing(0.21, 0.026, 0.048 - 0.216 * f, color)
                        b = wing(0.21, 0.026, 0.048 - 0.216 * (f + 0.23), color)
                        tip = wing(0.50 - 0.036 * f, 0.002, 0.020 - 0.248 * f, dark)
                        mesh.faces.append((a, tip, b))
                else:
                    tip = wing(
                        0.50, 0.003, -(0.23 if species == SWALLOW else 0.14), dark
                    )
                    mesh.faces.append((wrist, tip, elbow))
                # The fork is much deeper on a swallow than the fan-shaped crow tail.
                tail = [
                    vertex(
                        (x * sign, 0.005, z), (0.0, 1.0, 0.0), np.asarray(color) * 0.80
                    )
                    for x, z in (
                        (0.0, -0.13),
                        (0.042, -0.14),
                        (0.10, -(0.37 if species == SWALLOW else 0.27)),
                        (0.0, -(0.20 if species == SWALLOW else 0.29)),
                    )
                ]
                mesh.quad(*tail)
    return start, np.asarray(wing_weights, np.float32)


@ti.data_oriented
class BirdFlights:
    def __init__(self, normals, weights):
        self.local_normal = ti.Vector.field(3, ti.f32, len(normals))
        self.local_normal.from_numpy(np.asarray(normals, np.float32))
        self.wing = ti.field(ti.f32, len(weights))
        self.wing.from_numpy(weights)
        self.curves = ti.Vector.field(3, ti.f32, (MAX_FLOCK, 4))
        self.timing = ti.Vector.field(
            4, ti.f32, MAX_FLOCK
        )  # start, duration, phase, beats/s
        self.species = ti.field(ti.i32, ())
        self.species[None] = -1
        self.rng = np.random.default_rng()
        self.next = self.rng.uniform(1.8, 3.5)
        self.last_species = -1

    def schedule(self, t, eye, forward):
        if t < self.next:
            return
        rng = self.rng
        species = int(rng.choice([s for s in range(3) if s != self.last_species]))
        count = int(rng.integers(1, (7, 5, 4)[species] + 1))
        # Choose the crossing just once. Orbiting the camera cannot move an active flock.
        ahead = np.array([forward[0], 0.0, forward[2]])
        ahead /= max(1.0e-8, np.linalg.norm(ahead))
        side = np.cross(ahead, [0.0, 1.0, 0.0]) * rng.choice((-1, 1))
        distance = rng.uniform(24.0, 36.0)
        height = np.clip(eye[1] + distance * rng.uniform(0.085, 0.135), 8.5, 16.0)
        extent = 0.85 * distance + 4.0
        depth_change = distance * rng.uniform(0.30, 0.51) * rng.choice((-1, 1))
        controls = []
        for fraction in (-1.0, -0.38, 0.36, 1.0):
            p = (
                eye
                + ahead * (distance + fraction * depth_change + rng.uniform(-4.0, 4.0))
                + side * (fraction * extent)
            )
            p[1] = height + rng.uniform(-1.1, 1.1)
            controls.append(p)
        duration = rng.uniform(4.7, 8.5)
        start = max(self.next, t - duration * 0.50)
        curves = np.zeros((MAX_FLOCK, 4, 3), np.float32)
        timing = np.zeros((MAX_FLOCK, 4), np.float32)
        for i in range(count):
            stagger = (i // 2 + 1) * (1 if i % 2 else -1) if i else 0
            offset = ahead * stagger * 0.86 + side * (-i * 0.96)
            offset[1] = rng.uniform(-0.40, 0.40)
            curves[i] = controls + offset + rng.uniform(-0.26, 0.26, (4, 3))
            timing[i] = (
                start + i * 0.14,
                duration * rng.uniform(0.98, 1.02),
                rng.uniform(0, math.tau),
                (5.8, 3.7, 2.1)[species] * rng.uniform(0.88, 1.13),
            )
        self.curves.from_numpy(curves)
        self.timing.from_numpy(timing)
        self.species[None] = self.last_species = species
        self.next = start + duration * 1.02 + count * 0.14 + rng.uniform(8.0, 22.0)

    @ti.func
    def pose(self, i, slot, species, t, p):
        timing = self.timing[slot]
        u = (t - timing.x) / max(0.001, timing.y)
        visible = species == self.species[None] and timing.y > 0.0 and 0.0 <= u <= 1.0
        n = self.local_normal[i]
        if visible:
            a, b = self.curves[slot, 0], self.curves[slot, 1]
            c, d = self.curves[slot, 2], self.curves[slot, 3]
            v = 1.0 - u
            pos = v**3 * a + 3.0 * v * v * u * b + 3.0 * v * u * u * c + u**3 * d
            forward = (
                v * v * (b - a) + 2.0 * v * u * (c - b) + u * u * (d - c)
            ).normalized()
            right = V3(0.0, 1.0, 0.0).cross(forward).normalized()
            up = forward.cross(right)
            beat = t * timing.w * math.tau + timing.z
            duty = ti.math.smoothstep(
                -0.5,
                0.4,
                ti.sin(t * 1.7 + timing.z) + (0.62 if species == SWALLOW else -0.32),
            )
            bank = 0.22 * ti.sin(u * 5.0 + timing.z) + 0.18 * (2.0 * u - 1.0)
            angle = bank
            if self.wing[i] != 0.0:
                angle += ti.math.sign(self.wing[i]) * (
                    0.11 + duty * 0.86 * ti.sin(beat - 0.65 * abs(self.wing[i]))
                )
            x, y = ti.cos(angle), ti.sin(angle)
            lateral = right * x + up * y
            vertical = up * x - right * y
            pos.y += 0.05 * duty * ti.cos(beat)
            p = pos + lateral * p.x + vertical * p.y + forward * p.z
            n = lateral * n.x + vertical * n.y + forward * n.z
        return visible, p, n
