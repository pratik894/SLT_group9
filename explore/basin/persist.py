"""Does a pulse's effect persist under much longer training? Pulsed and unpulsed runs are
continued with SGD through several end losses; barrier between them at each matched loss."""
import sys
from .common import *

arch = sys.argv[1]
levels = [float(v) for v in sys.argv[2].split(",")]
s, data, model, init = setup(arch)
_, at_start = basin.sgd_run(s, data, model, init)
model.load_state_dict(init)
base = cs.train(model, "sgd", basin.SGD_LR, data, 0, 0, levels)
print("unpulsed steps", [st for st, _ in base], flush=True)
out = []
for o, length, start in [(None, 0, 0), ("sgd", 100, 0), ("muon", 100, 0), ("lion", 100, 0), ("adam", 25, 0), ("sgd", 400, 0),
                         ("muon", 400, s.pulse_starts[3]), ("sgd", 400, s.pulse_starts[-1])]:
    for child in range(2):
        seed = 1 + child
        model.load_state_dict(at_start[start])
        if length:
            opt = make_optimizer(o, model.parameters(), s.pulse_lrs[o], wd=0.0)
            for step in range(start, start + length):
                cs.train_step(model, opt, s.pulse_lrs[o], data, seed, step)
        reached = cs.train(model, "sgd", basin.SGD_LR, data, seed, start + length, levels)
        bars = [bar(model, w, bw, data) for (_, w), (_, bw) in zip(reached, base)]
        tests = [test(model, w, data)[0] for _, w in reached]
        out.append(dict(arch=arch, pulse=o, length=length, start=start, child=child, levels=levels[:len(reached)], barrier=bars,
                        steps=[st for st, _ in reached], test=tests))
        print(f"pulse {o} x{length} @ {start} child {child}: " + "  ".join(f"L={l}: {b:.3f}" for l, b in zip(levels, bars))
              + "  steps " + str([st for st, _ in reached]), flush=True)
        save(f"persist_{arch}", out)
