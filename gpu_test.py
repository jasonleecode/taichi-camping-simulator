import taichi as ti

# 初始化 Taichi，尝试使用 CUDA 或 Vulkan 等 GPU 后端
ti.init(arch=ti.gpu)

res = 800
pixels = ti.Vector.field(3, dtype=float, shape=(res, res))

@ti.kernel
def render(t: float):
    for i, j in pixels:  # 并行遍历所有像素
        c = ti.Vector([-0.8, ti.cos(t) * 0.2]) + (ti.Vector([i, j]) / res - 0.5) * 3.0
        z = c
        iterations = 0
        while z.norm() < 20 and iterations < 50:
            z = ti.Vector([z.x**2 - z.y**2, 2 * z.x * z.y]) + c
            iterations += 1
        pixels[i, j] = ti.Vector([1 - iterations * 0.02, 1 - iterations * 0.05, 1 - iterations * 0.1])

gui = ti.GUI("Taichi GPU Test - Mandelbrot", res=(res, res))

print("Starting Taichi GPU Demo...")
print(f"Backend: {ti.cfg.arch}")

t = 0.0
while gui.running:
    render(t)
    gui.set_image(pixels)
    gui.show()
    t += 0.03
