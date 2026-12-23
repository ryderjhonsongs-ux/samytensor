import math
from samytensor import Context, backend_info

info = backend_info()
print(f"Backend: {info['backend']} (neon={info['neon']}, fma={info['fma']})")

ctx = Context(arena_bytes=256 * 1024, max_ops=1024)
ctx.seed(1234)

a = ctx.tensor([[1, 2, 3], [4, 5, 6]])
b = ctx.tensor([[7, 8], [9, 10], [11, 12]])
assert (a @ b).to_list() == [[58.0, 64.0], [139.0, 154.0]]
print("[OK] matmul 2x3 @ 3x2")

x = ctx.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = ctx.tensor([[0], [1], [1], [0]])
w1 = ctx.randn(2, 8, scale=0.8, requires_grad=True)
b1 = ctx.zeros(1, 8, requires_grad=True)
w2 = ctx.randn(8, 1, scale=0.8, requires_grad=True)
b2 = ctx.zeros(1, 1, requires_grad=True)
params = [w1, b1, w2, b2]

used_before = ctx.arena_used
for _ in range(2500):
    with ctx.step():
        loss = ((x @ w1).add_bias(b1).relu() @ w2).add_bias(b2).mse(y)
        loss.backward()
        final_loss = loss.item()
        for p in params:
            p.sgd(0.08)
            p.zero_grad()

assert used_before == ctx.arena_used
assert final_loss < 0.05
with ctx.step():
    preds = ((x @ w1).add_bias(b1).relu() @ w2).add_bias(b2).to_list()
print(f"[OK] XOR convergido! loss={final_loss:.5f} | arena={ctx.arena_used} bytes (constante!)")
for inp, out, tgt in zip(x.to_list(), preds, y.to_list()):
    print(f"     {inp} -> {out[0]:.3f} (esperado {tgt[0]:.1f})")
    assert math.fabs(out[0] - tgt[0]) < 0.25
print("\nTODOS LOS TESTS PYTHON PASARON!")
