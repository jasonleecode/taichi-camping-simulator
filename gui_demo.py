import taichi as ti
import numpy as np

ti.init(arch=ti.gpu)

# 粒子参数
n_particles = 10000
res = 800
dt = 2e-4
substeps = 10

# 定义存储粒子的字段
pos = ti.Vector.field(2, dtype=float, shape=n_particles)
vel = ti.Vector.field(2, dtype=float, shape=n_particles)
colors = ti.field(dtype=ti.i32, shape=n_particles)

@ti.kernel
def init():
    for i in range(n_particles):
        pos[i] = [ti.random(), ti.random()]
        vel[i] = [0, 0]
        # 手动计算十六进制颜色: (R << 16) | (G << 8) | B
        r = ti.cast(pos[i].x * 255, ti.i32)
        g = ti.cast(pos[i].y * 255, ti.i32)
        b = ti.cast(0.5 * 255, ti.i32)
        colors[i] = (r << 16) | (g << 8) | b

@ti.kernel
def update(mouse_pos: ti.types.vector(2, float), mouse_clicked: bool):
    for i in range(n_particles):
        # 1. 基础重力
        vel[i].y -= 9.8 * 0.1
        
        # 2. 鼠标吸引力 (如果点击鼠标)
        if mouse_clicked:
            r = pos[i] - mouse_pos
            dist = r.norm()
            if dist > 0.01:
                vel[i] -= r / (dist**3) * 0.002
        
        # 3. 更新位置
        pos[i] += vel[i] * dt
        
        # 4. 边界碰撞检测
        if pos[i].x < 0 or pos[i].x > 1:
            vel[i].x *= -0.8
            pos[i].x = ti.max(0, ti.min(1, pos[i].x))
        if pos[i].y < 0 or pos[i].y > 1:
            vel[i].y *= -0.8
            pos[i].y = ti.max(0, ti.min(1, pos[i].y))
        
        # 5. 阻尼（空气阻力）
        vel[i] *= 0.999

def main():
    init()
    gui = ti.GUI("Taichi Particle Test", res=(res, res))
    
    print("Demo Instructions:")
    print(" - Click and hold Left Mouse Button to attract particles.")
    print(" - Press 'r' to reset simulation.")
    
    while gui.running:
        # 检测按键
        if gui.get_event(ti.GUI.PRESS):
            if gui.event.key == 'r':
                init()
        
        # 获取鼠标状态
        mouse_pos = gui.get_cursor_pos()
        mouse_clicked = gui.is_pressed(ti.GUI.LMB)
        
        # 物理步进
        for _ in range(substeps):
            update(ti.Vector([mouse_pos[0], mouse_pos[1]]), mouse_clicked)
        
        # 渲染粒子，使用计算好的颜色
        gui.circles(pos.to_numpy(), radius=1.5, color=colors.to_numpy())
        gui.show()

if __name__ == "__main__":
    main()
