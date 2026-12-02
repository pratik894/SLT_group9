"""Direct test of the cone picture: at step t of the unpulsed SGD run, rotate the displacement
from the init by an angle theta (keeping its length), towards either a random direction or the
direction of the first SGD pulse's effect, then train on with SGD. If basins are cones at the
init, the barrier to the unpulsed destination depends on theta and not on t."""
import copy, math, sys
import torch
from .common import *

arch = sys.argv[1]
s, data, model, init = setup(arch)
unpulsed, at_start = basin.sgd_run(s, data, model, init)
SEED = 1
keys = list(init)
shapes = [init[k].shape for k in keys]
sizes = [init[k].numel() for k in keys]

def unflat(v):
    return {k: p.view(sh) for k, p, sh in zip(keys, v.split(sizes), shapes)}

first = s.pulse_starts[0]
pulse = basin.flat(basin.after_pulse(s, data, model, at_start[first], "sgd", first, SEED)) - \
    basin.flat(basin.after_pulse(s, data, model, at_start[first], None, first, SEED))
torch.manual_seed(1)
dirs = {"random": torch.randn_like(pulse), "pulse": pulse}
i0, u0 = basin.flat(init), basin.flat(unpulsed)
out = []
for t in s.pulse_starts[2:]:
    m = basin.flat(at_start[t]) - i0
    for name, d in dirs.items():
        u = d - (d @ m) / (m @ m) * m          # orthogonal to the displacement
        u = u / u.norm() * m.norm()
        for deg in (15, 30, 45, 60, 75, 90):
            th = math.radians(deg)
            model.load_state_dict(unflat(i0 + math.cos(th) * m + math.sin(th) * u))
            [(_, w)] = cs.train(model, "sgd", basin.SGD_LR, data, SEED, t, [s.end_loss])
            cosf = torch.nn.functional.cosine_similarity(basin.flat(w) - i0, u0 - i0, dim=0).item()
            b = bar(model, w, unpulsed, data)
            out.append(dict(arch=arch, t=t, direction=name, angle=deg, moved=m.norm().item(), barrier=b, final_cos=cosf))
            print(f"t {t:4d} moved {m.norm().item():5.2f} {name:6s} rotate {deg:2d} deg: barrier {b:.3f} final cos {cosf:.2f}", flush=True)
            save(f"rotate_{arch}", out)
