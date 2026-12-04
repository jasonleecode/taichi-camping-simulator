"""三维体素树。左键落叶，按住右键左右拖动旋转，Esc 退出。"""
import math
import time

import numpy as np
import taichi as ti


SIZE = 80
WIDTH, HEIGHT = 320, 240
SCALE = 3
CAPACITY = 512
CENTER = 40
# 索引依次为背景、土壤、岩层、草地、树皮和树叶。
PALETTE = [
    0x000000, 0x855740, 0xB17B53, 0x65524A, 0x759251, 0x9CB55E,
    0x603D32, 0x82553B, 0xA37049, 0x5B792F, 0x759137, 0x9AAD41,
    0xBBC657, 0xD6D66B, 0xE3AE43, 0xD28139,
]
LEAF = 9


def make_tree():
    rng = np.random.default_rng(41)
    grid = np.zeros((SIZE,) * 3, np.int32)
    x, y, z = np.ogrid[:SIZE, :SIZE, :SIZE]
    ground = (np.maximum(abs(x-CENTER), abs(z-CENTER)) < 28) & (
        abs(x-CENTER) + abs(z-CENTER) < 46)
    grid[ground & (y >= 2) & (y < 7)] = 1
    grid[ground & (y == 3)] = 2
    grid[ground & (y == 2)] = 3
    grid[ground & (y == 7)] = 4
    for _ in range(150):
        a, b = rng.integers(14, 66, size=2)
        patch = grid[a:a+2, 7, b:b+2]
        patch[patch == 4] = 5

    def branch(start, end, r0, r1):
        start, end = np.array(start), np.array(end)
        for t in np.linspace(0, 1, int(np.linalg.norm(end-start)*1.4)+2):
            a, b, c = start + (end-start)*t
            radius = r0*(1-t) + r1*t
            inside = (x-a)**2 + (y-b)**2 + (z-c)**2 <= radius**2
            grid[inside] = 7
            grid[inside & ((x + 2*z + y//6) % 7 == 0)] = 6
            grid[inside & ((2*x + z + y//9) % 9 == 0)] = 8

    base, fork = (40, 8, 40), (38, 26, 41)
    branch(base, fork, 4.2, 2.9)
    branch(fork, (42, 47, 39), 3, 1)
    crowns = [(42, 54, 39, 11, 10)]
    for i in range(10):
        angle = i*2.4
        dx, dz = math.cos(angle), math.sin(angle)
        branch(base, (40+9*dx, 8, 40+9*dz), 2.6, 0.8)
        radius = rng.uniform(13, 20)
        height = rng.uniform(35, 47)
        elbow = (38+dx*9, height-10, 41+dz*9)
        tip = (40+dx*radius, height, 40+dz*radius)
        branch((38, height-19, 41), elbow, 2.6, 1.8)
        branch(elbow, tip, 1.8, 1)
        crowns.append((*tip, rng.uniform(9, 12), rng.uniform(7, 10)))
    for a, b, c, radius, tall in sorted(crowns, key=lambda p: p[1]):
        # 小块色斑和略不规则的椭球轮廓保留清晰的像素簇。
        noise = rng.random((40, 40, 40)).repeat(2, 0).repeat(2, 1).repeat(2, 2)
        shape = ((x-a)/radius)**2 + ((y-b)/tall)**2 + ((z-c)/radius)**2
        mask = shape < 0.95 + noise*0.22
        light = (y-b)/tall - (x-a)/(3*radius) + noise*0.72
        grid[mask] = (LEAF + np.clip(np.floor(light[mask]*2+1.4), 0, 4)).astype(int)
    return grid


@ti.data_oriented
class Grove:
    def __init__(self):
        self.blocks = ti.field(ti.i32, shape=(SIZE,)*3)
        self.loose = ti.field(ti.i32, shape=(SIZE,)*3)
        self.p = ti.Vector.field(3, ti.f32, shape=CAPACITY)
        self.motion = ti.Vector.field(3, ti.f32, shape=CAPACITY)
        self.tint = ti.field(ti.i32, shape=CAPACITY)
        self.palette = ti.Vector.field(3, ti.f32, shape=len(PALETTE))
        self.frame = ti.Vector.field(3, ti.f32, shape=(WIDTH, HEIGHT))
        self.screen = ti.Vector.field(3, ti.f32, shape=(WIDTH*SCALE, HEIGHT*SCALE))
        self.hit = ti.Vector.field(3, ti.i32, shape=(WIDTH, HEIGHT))
        self.grid = make_tree()
        self.blocks.from_numpy(self.grid)
        self.palette.from_numpy(np.array([[(c >> s & 255)/255 for s in (16, 8, 0)]
                                          for c in PALETTE], dtype=np.float32))
        exposed = (self.grid >= LEAF) & (np.roll(self.grid, 1, axis=1) == 0)
        self.anchors = np.argwhere(exposed)
        self.rng = np.random.default_rng()
        self.next_slot = 0

    def drop(self, uv):
        ix, iy = [int(np.clip(v*n, 0, n-1)) for v, n in zip(uv, (WIDTH, HEIGHT))]
        point = np.array(self.hit[ix, iy])
        pool = self.anchors
        if point[1] >= 0:
            distance = ((pool-point)**2).sum(axis=1)
            pool = pool[np.argpartition(distance, 95)[:96]]
        for index in self.rng.choice(len(pool), self.rng.integers(7, 15), replace=False):
            cell = pool[index]
            i = self.next_slot
            self.next_slot = (i+1) % CAPACITY
            self.p[i] = cell + (0.5, -0.6, 0.5)
            self.motion[i] = self.rng.uniform(0, 6.28), self.rng.uniform(5, 9), self.rng.uniform(1.8, 3.6)
            self.tint[i] = self.rng.choice((11, 12, 13, 14, 15))

    @ti.kernel
    def advance(self, dt: ti.f32, now: ti.f32):
        for i in self.tint:
            if self.tint[i] != 0:
                p, m = self.p[i], self.motion[i]
                floor = 8.1
                a, b = int(p.x), int(p.z)
                if 0 <= a < SIZE and 0 <= b < SIZE:
                    if self.blocks[a, 7, b] == 0:
                        floor = -2.0
                if p.y > floor:
                    phase = now*m.z + m.x
                    p += dt*ti.Vector([1.2+3.8*ti.sin(phase), -m.y*(0.8+0.2*ti.cos(phase)),
                                       2.2*ti.cos(phase*0.8)])
                    p.y = ti.max(p.y, floor)
                    self.p[i] = p
                if -1 < p.y and 1 <= p.x < SIZE-1 and 1 <= p.z < SIZE-1:
                    cell = ti.cast(p, ti.i32)
                    ti.atomic_max(self.loose[cell], self.tint[i])
                    offset = ti.Vector([1, 0, 0])
                    if ti.sin(now*m.z+m.x) < 0 and p.y > floor:
                        offset = ti.Vector([0, 0, 1])
                    ti.atomic_max(self.loose[cell+offset], self.tint[i])

    @ti.kernel
    def render(self, angle: ti.f32):
        for i, j in self.frame:
            cs, sn = ti.cos(angle), ti.sin(angle)
            right = ti.Vector([cs, 0.0, -sn])
            up = ti.Vector([-0.36*sn, 0.93295, -0.36*cs])
            ray = up.cross(right)
            origin = (ti.Vector([40.0, 30.0, 40.0]) - ray*140 +
                      ((i+0.5-WIDTH/2)*right + (j+0.5-HEIGHT/2)*up)*0.37)
            inv = ti.Vector([1.0/(ray[k] if abs(ray[k]) > 1e-7 else 1e-7) for k in ti.static(range(3))])
            a, b = -origin*inv, (SIZE-origin)*inv
            near, far = ti.min(a,b).max(), ti.max(a,b).min()
            color = ti.Vector([0.91, 0.91, 0.77])*(1-j/HEIGHT) + ti.Vector([0.56, 0.77, 0.80])*(j/HEIGHT)
            self.hit[i,j] = ti.Vector([-1,-1,-1])
            if near < far:
                cell = ti.cast(ti.floor(origin+ray*(near+0.001)), ti.i32)
                step = ti.Vector([1 if ray[k] >= 0 else -1 for k in ti.static(range(3))])
                edge = (cell+(step+1)//2-origin)*inv
                axis = 1
                while cell.min() >= 0 and cell.max() < SIZE:
                    material = ti.max(self.blocks[cell], self.loose[cell])
                    if material != 0:
                        shade = 1.04 if axis == 1 else (0.86 if axis == 0 else 0.72)
                        if material <= 5 and cell.y == 7:
                            shade *= 0.84 + 0.16*ti.min(1.0, ((cell.x-41)**2+(cell.z-41)**2)/410.0)
                        color = self.palette[material]*shade
                        self.hit[i,j] = cell
                        break
                    axis = 0
                    if edge.y < edge.x:
                        axis = 1
                    if edge.z < edge[axis]:
                        axis = 2
                    cell[axis] += step[axis]
                    edge[axis] += abs(inv[axis])
            self.frame[i,j] = color

    @ti.kernel
    def upscale(self):
        for i,j in self.screen:
            self.screen[i,j] = self.frame[i//SCALE,j//SCALE]


def main():
    try:
        ti.init(arch=ti.cuda, enable_fallback=False)
    except RuntimeError:
        ti.init(arch=ti.vulkan, enable_fallback=False)
    backend = ti.lang.impl.current_cfg().arch.name.upper()
    grove = Grove()
    gui = ti.GUI("Pixel Oak", res=(WIDTH*SCALE, HEIGHT*SCALE))
    angle = 0.65
    grove.render(angle)
    previous = sample = time.perf_counter()
    frames, elapsed, fps = 0, 0.0, 0.0
    last_x = None
    while gui.running:
        now = time.perf_counter()
        dt = min(now-previous, 0.05)
        elapsed += dt
        previous = now
        for event in gui.get_events(ti.GUI.PRESS):
            if event.key in (ti.GUI.ESCAPE, ti.GUI.EXIT):
                return
            if event.key == ti.GUI.LMB:
                grove.drop(event.pos)
        x = gui.get_cursor_pos()[0]
        if gui.is_pressed(ti.GUI.RMB):
            if last_x is not None:
                angle += (x-last_x)*5
            last_x = x
        else:
            last_x = None
        grove.loose.fill(0)
        grove.advance(dt, elapsed)
        grove.render(angle)
        grove.upscale()
        gui.set_image(grove.screen)
        label = f"{fps:.0f} FPS" if fps else "..."
        gui.text(f"{label}   /   {backend}", (0.025, 0.96), 18, 0x263E3D)
        gui.show()
        frames += 1
        end = time.perf_counter()
        if end-sample >= 0.5:
            fps = frames/(end-sample)
            frames, sample = 0, end


if __name__ == "__main__":
    main()
