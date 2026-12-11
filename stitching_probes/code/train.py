import os, sys, time, json, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(int(os.environ.get("NT", "1")))
opt_name, seed = sys.argv[1], int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else STEPS
lr = float(sys.argv[4]) if len(sys.argv) > 4 else LRS[opt_name]
out = f"{ROOT}/runs/{sys.argv[5] if len(sys.argv) > 5 else 'main'}/{opt_name}_s{seed}"; os.makedirs(out, exist_ok=True)
torch.manual_seed(0); model = GPT()                      # shared init across all runs
opt = make_opt(opt_name, model.parameters(), lr)
CK = set(list(range(0, steps + 1, 100)))
log = []; t0 = time.time()
for step in range(steps + 1):
    if step in CK:
        model.eval(); L = eval_loss(model); model.train(); log.append((step, L))
        torch.save(model.state_dict(), f"{out}/ck{step:05d}.pt")
        print(step, round(L, 4), f"{time.time()-t0:.0f}s", flush=True)
    if step == steps: break
    for gr in opt.param_groups: gr["lr"] = lr_at(step, lr, steps)
    x, y = get_batch(seed, step)
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
json.dump(log, open(f"{out}/log.json", "w"))
