"""Does LR warmup move the onset of basin instability? Each optimizer at 1x, 2x and 3x its fastest
LR, for several warmup lengths, three data orders: steps, test loss, barrier between data orders."""
import itertools, sys
from .common import *

arch = sys.argv[1]
fast = {"cnn": {"sgd": 0.06, "adam": 3e-3, "lion": 4.5e-4, "muon": 1e-2}, "mlp": {"sgd": 0.045, "adam": 1e-3, "lion": 1e-4, "muon": 1e-2},
        "vit": {"sgd": 0.045, "adam": 2e-3, "lion": 6e-4, "muon": 5e-3}}[arch]
s, data, model, init = setup(arch)
cs.MAX_STEPS = 12000
out = []
for o, mult, warm in itertools.product(fast, (1, 2, 3), (1, 40, 160, 640, 2560)):
    cs.WARMUP = warm
    ws, steps, tests = [], [], []
    for seed in range(3):
        model.load_state_dict(init)
        r = cs.train(model, o, fast[o] * mult, data, seed, 0, [s.end_loss])
        if not r:
            break
        ws.append(r[0][1]); steps.append(r[0][0]); tests.append(test(model, r[0][1], data)[0])
    if len(ws) < 3:
        print(f"{o} x{mult} warmup {warm}: not reached", flush=True)
        continue
    b = sum(bar(model, a, c, data) for a, c in itertools.combinations(ws, 2)) / 3
    out.append(dict(arch=arch, opt=o, mult=mult, warmup=warm, barrier=b, steps=sum(steps) / 3, test=sum(tests) / 3))
    print(f"{o:5s} x{mult} warmup {warm:4d}: steps {sum(steps)/3:6.0f} test {sum(tests)/3:.3f} barrier {b:.3f}", flush=True)
    save(f"warm_{arch}", out)
