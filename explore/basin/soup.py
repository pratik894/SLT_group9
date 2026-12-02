"""Optimizer soups. Fork the SGD run at step t into four children finished (to the end loss)
either by SGD with four data orders or by four different optimizers at their fastest LRs
(fresh state, own data order). Compare the children, their weight average (soup) and their
prediction ensemble on the test set."""
import sys
import torch
import torch.nn.functional as F
from .common import *

arch = sys.argv[1]
fast = {"cnn": {"sgd": 0.06, "adam": 3e-3, "lion": 4.5e-4, "muon": 1e-2}, "mlp": {"sgd": 0.045, "adam": 1e-3, "lion": 1e-4, "muon": 1e-2},
        "vit": {"sgd": 0.045, "adam": 2e-3, "lion": 6e-4, "muon": 5e-3}}[arch]
s, data, model, init = setup(arch)
_, at_start = basin.sgd_run(s, data, model, init)
xt, yt = data["test"]
out = []
families = {"sgd x4 orders": [("sgd", basin.SGD_LR)] * 4, "4 optimizers": list(fast.items()),
            "adam x4 orders": [("adam", fast["adam"])] * 4, "muon x4 orders": [("muon", fast["muon"])] * 4}
for t in s.pulse_starts:
    for fam, members in families.items():
        ws, logps, losses, accs = [], [], [], []
        for child, (o, lr) in enumerate(members):
            model.load_state_dict(at_start[t])
            [(_, w)] = cs.train(model, o, lr, data, 1 + child, t, [s.end_loss])
            model.load_state_dict(w)
            lp, l, a = cs.evaluate(model, xt, yt)
            ws.append(w); logps.append(lp); losses.append(l); accs.append(a)
        soup = {k: torch.stack([w[k] for w in ws]).mean(0) for k in ws[0]}
        model.load_state_dict(soup)
        _, sl, sa = cs.evaluate(model, xt, yt)
        _, strain, _ = cs.evaluate(model, *data["monitor"])
        ens = torch.logsumexp(torch.stack(logps), 0) - torch.log(torch.tensor(4.0))
        el, ea = F.nll_loss(ens, yt).item(), (ens.argmax(1) == yt).float().mean().item()
        res = dict(arch=arch, t=t, family=fam, member_loss=sum(losses) / 4, member_acc=sum(accs) / 4, soup_loss=sl, soup_acc=sa,
                   soup_train=strain, ens_loss=el, ens_acc=ea)
        out.append(res)
        print(f"t {t:4d} {fam:15s} members {res['member_loss']:.3f}/{res['member_acc']:.3f}  soup {sl:.3f}/{sa:.3f} (train {strain:.3f})  "
              f"ensemble {el:.3f}/{ea:.3f}", flush=True)
        save(f"soup_{arch}", out)
