import time
from samytensor import Context, backend_info

print(backend_info()["backend"])
for n in (64, 256, 512):
    ctx = Context(arena_bytes=64 << 20)
    a = ctx.randn(n, n, requires_grad=True)
    b = ctx.randn(n, n, requires_grad=True)
    y = ctx.zeros(n, n)
    for nombre, grad in (("forward", False), ("forward+backward", True)):
        mejor = 1e9
        for _ in range(7):
            t = time.perf_counter()
            with ctx.step():
                c = a @ b
                if grad:
                    c.mse(y).backward()
            mejor = min(mejor, time.perf_counter() - t)
        print(f"{n}x{n} {nombre}: {mejor * 1000:.2f} ms")
