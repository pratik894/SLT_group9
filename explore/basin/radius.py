"""How large a kick does the basin tolerate at step t? For the direction of the first pulse's
effect (sgd pulse) and for a random direction (same per-tensor proportions), bisect the scale at
which the barrier to the unpulsed destination crosses 0.05. Compare with the distance the SGD
run has moved from the init and with its loss."""
import copy, math, sys
import torch
from .common import *

arch = sys.argv[1]
s, data, model, init = setup(arch)
unpulsed, at_start = basin.sgd_run(s, data, model, init)
K, SEED, THRESH = basin.KICK_LENGTH, 1, 0.05

def after(start, opt_name):
    model.load_state_dict(at_start[start])
    if opt_name:
        basin.run_steps(model, data, opt_name, lambda step: s.pulse_lrs[opt_name], start, K, SEED)
    else:
        basin.run_steps(model, data, "sgd", lambda step: cs.warmed_up(basin.SGD_LR, step), start, K, SEED)
    return copy.deepcopy(model.state_dict())

def barrier_from(w, start):
    model.load_state_dict(w)
    [(_, dest)] = cs.train(model, "sgd", basin.SGD_LR, data, SEED, start + K, [s.end_loss])
    return bar(model, dest, unpulsed, data)

first = s.pulse_starts[0]
d0 = sub(after(first, "sgd"), after(first, None))
torch.manual_seed(1)
rnd = {k: torch.randn_like(v) for k, v in d0.items()}
rnd = {k: v * d0[k].norm() / v.norm() for k, v in rnd.items()}
out = []
for t in s.pulse_starts:
    base = after(t, None)
    model.load_state_dict(at_start[t]); loss_t = cs.evaluate(model, *data["monitor"])[1]
    res = dict(arch=arch, t=t, moved=norm(sub(at_start[t], init)), loss=loss_t, unit=norm(d0))
    for name, d in (("pulse_dir", d0), ("random_dir", rnd)):
        lo, hi = 0.0, 1.0
        while barrier_from(add(base, d, hi), t) < THRESH and hi < 64:
            lo, hi = hi, hi * 2
        for _ in range(5):
            mid = math.sqrt(lo * hi) if lo > 0 else hi / 2
            if barrier_from(add(base, d, mid), t) < THRESH:
                lo = mid
            else:
                hi = mid
        res[name] = math.sqrt(lo * hi) * norm(d0) if lo > 0 else hi / 2 * norm(d0)
    out.append(res)
    print(f"t {t:4d} moved {res['moved']:6.2f} loss {loss_t:.3f}  critical kick size: pulse direction {res['pulse_dir']:6.2f}  random {res['random_dir']:6.2f}", flush=True)
    save(f"radius_{arch}", out)
