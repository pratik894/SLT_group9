"""Which layer's early dynamics pick the basin? A 100-step pulse at step 0 in which only one
parameter tensor group (layer) is driven by the pulse optimizer and the rest by SGD; then SGD
to the end loss. Barrier to the unpulsed destination, per layer. Also: all layers but one."""
import sys
from .common import *

arch = sys.argv[1]
s, data, model, init = setup(arch)
unpulsed, at_start = basin.sgd_run(s, data, model, init)
K = 100
groups = {}
for name, p in model.named_parameters():
    groups.setdefault(name.rsplit(".", 1)[0] if arch != "vit" else ".".join(name.split(".")[:3]), []).append(p)
print("layers:", {g: sum(p.numel() for p in ps) for g, ps in groups.items()}, flush=True)
out = []
for o in ("sgd", "muon", "adam"):
    lr = s.pulse_lrs[o]
    for mode in ("only", "all_but"):
        for g in groups:
            bars = []
            for seed in (1, 2):
                model.load_state_dict(at_start[0])
                chosen = [p for h, ps in groups.items() for p in ps if (h == g) == (mode == "only")]
                rest = [p for h, ps in groups.items() for p in ps if (h == g) != (mode == "only")]
                po = make_optimizer(o, chosen, lr, wd=0.0)
                so = make_optimizer("sgd", rest, basin.SGD_LR, wd=0.0)
                x, y = data["train"]
                for step in range(K):
                    for grp in po.param_groups: grp["lr"] = lr
                    for grp in so.param_groups: grp["lr"] = cs.warmed_up(basin.SGD_LR, step)
                    idx = cs.batch_indices(seed, step, len(x)).to(x.device)
                    loss = torch.nn.functional.cross_entropy(model(x[idx]), y[idx])
                    po.zero_grad(set_to_none=True); so.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cs.CLIP)
                    po.step(); so.step()
                [(_, w)] = cs.train(model, "sgd", basin.SGD_LR, data, seed, K, [s.end_loss])
                bars.append(bar(model, w, unpulsed, data))
            out.append(dict(arch=arch, pulse=o, mode=mode, layer=g, barrier=sum(bars) / 2))
            print(f"pulse {o:5s} {mode:7s} {g:12s}: barrier {sum(bars)/2:.3f}", flush=True)
            save(f"layer_{arch}", out)
