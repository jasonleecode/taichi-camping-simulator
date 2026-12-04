import taichi as ti
import time

ti.init(arch=ti.gpu)

n = 4096
a = ti.field(dtype=ti.f32, shape=(n, n))
b = ti.field(dtype=ti.f32, shape=(n, n))
c = ti.field(dtype=ti.f32, shape=(n, n))

@ti.kernel
def matmul():
    for i, j in c:
        acc = 0.0
        for k in range(n):
            acc += a[i, k] * b[k, j]
        c[i, j] = acc

print(f"Testing GPU: {ti.cfg.arch}")
print(f"Matrix size: {n}x{n}")

# Warmup
matmul()
ti.sync()

start = time.time()
iters = 10
for _ in range(iters):
    matmul()
ti.sync()
end = time.time()

avg_time = (end - start) / iters
flops = 2 * (n**3) / avg_time / 1e12
print(f"Average time for {iters} iterations: {avg_time:.4f} s")
print(f"Performance: {flops:.2f} TFLOPS")
