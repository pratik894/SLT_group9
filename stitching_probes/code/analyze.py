# Stitching + probes + GULP at matched loss.  usage: python analyze.py TARGET_LOSS TAG
import os, sys, json, glob, itertools, math, time, numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
OPTS = ["sgd", "adamw", "lion"]; SEEDS = [0, 1, 2]
TARGET = float(sys.argv[1]); TAG = sys.argv[2]; OUT = f"{ROOT}/out/{TAG}"; os.makedirs(OUT, exist_ok=True)
FIT_STEPS = 400

def pick(o, s):
    log = json.load(open(f"{ROOT}/runs/main/{o}_s{s}/log.json"))
    if os.environ.get("STEP"): return [r for r in log if r[0] == int(os.environ["STEP"])][0]
    st, L = min(log, key=lambda r: abs(r[1] - TARGET)); return st, L
def load(o, s, st):
    m = GPT(); m.load_state_dict(torch.load(f"{ROOT}/runs/main/{o}_s{s}/ck{st:05d}.pt")); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
SNAP = {(o, s): pick(o, s) for o in OPTS for s in SEEDS} if os.environ.get("NOSNAP") is None else {}

def stitch_job(args):
    (oa, sa), (ob, sb), k = args
    torch.set_num_threads(1); torch.manual_seed(0)
    A, B = load(oa, sa, SNAP[(oa, sa)][0]), load(ob, sb, SNAP[(ob, sb)][0])
    # least-squares affine map from A's layer-k residual to B's, on 32k train positions
    xs = torch.cat([get_batch(999, i)[0] for i in range(16)])
    with torch.no_grad():
        ha, hb = A.bottom(xs, k).reshape(-1, D), B.bottom(xs, k).reshape(-1, D)
        Xa = torch.cat([ha, torch.ones(len(ha), 1)], 1)
        Wls = torch.linalg.lstsq(Xa.double(), hb.double()).solution.float()
        r2 = 1 - ((Xa @ Wls - hb) ** 2).sum() / ((hb - hb.mean(0)) ** 2).sum()
    lin = torch.nn.Linear(D, D)
    with torch.no_grad(): lin.weight.copy_(Wls[:D].T); lin.bias.copy_(Wls[D])
    def stitched_loss(X, Y):
        with torch.no_grad(): return F.cross_entropy(B.top(lin(A.bottom(X, k)), k).reshape(-1, V), Y.reshape(-1)).item()
    L_ls = stitched_loss(EX, EY)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-3)
    for i in range(FIT_STEPS):
        x, y = get_batch(777, i)
        with torch.no_grad(): h = A.bottom(x, k)
        loss = F.cross_entropy(B.top(lin(h), k).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    L_task = stitched_loss(EX, EY)
    return dict(A=[oa, sa], B=[ob, sb], k=k, r2=float(r2), L_ls=L_ls, L_task=L_task,
                L_A=eval_loss(A), L_B=eval_loss(B))

# ---------------- probes ----------------
itos = {i: c for c, i in stoi.items()}
def char_class(c):
    if c in "aeiou": return 0
    if c.islower(): return 1
    if c.isupper(): return 2
    if c in " \n": return 3
    return 4
def probe_targets():
    X, Y = PX.numpy(), PY.numpy(); n, T = X.shape
    t = {}
    t["next-char class"] = np.vectorize(lambda i: char_class(itos[i]))(Y)
    prev = np.full_like(X, -1); prev[:, 1:] = X[:, :-1]; t["previous char"] = prev
    back3 = np.full_like(X, -1); back3[:, 3:] = X[:, :-3]; t["char 3 back"] = back3
    wp = np.zeros_like(X)
    for r in range(n):
        c = 0
        for j in range(T):
            ch = itos[X[r, j]]
            c = 0 if not ch.isalpha() else c + 1; wp[r, j] = min(c, 5)
    t["position in word"] = wp
    t["position in context"] = np.tile(np.arange(T) // 8, (n, 1))
    lines = np.zeros_like(X)    # chars since last newline, bucketed
    for r in range(n):
        c = 0
        for j in range(T):
            c = 0 if itos[X[r, j]] == "\n" else c + 1; lines[r, j] = min(c // 10, 5)
    t["position in line"] = lines
    return t
def fit_probe(Xtr, ytr, Xte, yte, wd=1e-3):
    Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    classes, ytr_i = np.unique(ytr, return_inverse=True); cmap = {c: i for i, c in enumerate(classes)}
    yte_i = torch.tensor([cmap.get(c, -1) for c in yte]); ytr_i = torch.tensor(ytr_i)
    lin = torch.nn.Linear(Xtr.shape[1], len(classes)); opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = F.cross_entropy(lin(Xtr), ytr_i) + wd * (lin.weight ** 2).sum(); l.backward(); return l
    opt.step(closure)
    with torch.no_grad(): return float((lin(Xte).argmax(1) == yte_i).float().mean())
def probe_job(args):
    o, s = args
    torch.set_num_threads(1)
    M = load(o, s, SNAP[(o, s)][0])
    with torch.no_grad(): R = [r[:, 4:].reshape(-1, D).numpy() for r in M.reps(PX)]   # skip first 4 positions
    tg = probe_targets(); n_seq = PX.shape[0]; T = CTX - 4
    tr = np.arange(n_seq * T) < (n_seq // 2) * T      # split by sequence
    res = {}
    for name, y in tg.items():
        y = y[:, 4:].reshape(-1)
        for k, X in enumerate(R):
            res[f"{name}|{k}"] = fit_probe(X[tr], y[tr], X[~tr], y[~tr])
    return dict(o=o, s=s, acc=res)

# ---------------- GULP / JS (precondition check) ----------------
def _prep(X):
    X = X - X.mean(0); X = X / np.sqrt((X ** 2).sum(1).mean())
    s, U = np.linalg.eigh(X.T @ X / len(X)); return np.clip(s, 0, None), X @ U
def gulp(XA, XB, lam=0.1):
    (s, ZA), (t, ZB) = _prep(XA), _prep(XB)
    C = ZA.T @ ZB / len(ZA); ia, ib = 1 / (s + lam), 1 / (t + lam)
    d2 = ((s * ia) ** 2).sum() + ((t * ib) ** 2).sum() - 2 * (ia[:, None] * C ** 2 * ib[None]).sum()
    return math.sqrt(max(d2, 0.0))
def gulp_js():
    R, LP = {}, {}
    for key in SNAP:
        M = load(*key, SNAP[key][0])
        with torch.no_grad():
            R[key] = [r[:, 4:].reshape(-1, D).double().numpy() for r in M.reps(PX)] + \
                     [M.ln_f(M.reps(PX)[-1])[:, 4:].reshape(-1, D).double().numpy()]
            LP[key] = M(PX)[:, 4:].log_softmax(-1).reshape(-1, V).numpy()
    def js(a, b):
        pa, pb = np.exp(a), np.exp(b); lm = np.log(0.5 * (pa + pb) + 1e-30)
        return float(np.mean(0.5 * (pa * (a - lm)).sum(1) + 0.5 * (pb * (b - lm)).sum(1)))
    out = {}
    for o in OPTS:
        for a, b in itertools.combinations(SEEDS, 2):
            out.setdefault(f"floor_{o}", []).append([gulp(x, y) for x, y in zip(R[(o, a)], R[(o, b)])] + [js(LP[(o, a)], LP[(o, b)])])
    for A, B in itertools.combinations(OPTS, 2):
        for s in SEEDS:
            out.setdefault(f"{A}-{B}", []).append([gulp(x, y) for x, y in zip(R[(A, s)], R[(B, s)])] + [js(LP[(A, s)], LP[(B, s)])])
    return {k: np.mean(v, 0).tolist() for k, v in out.items()}

def main():
    t0 = time.time()
    json.dump({f"{o}_s{s}": v for (o, s), v in SNAP.items()}, open(f"{OUT}/snap.json", "w"), indent=1)
    print("snapshots:", SNAP, flush=True)
    gj = gulp_js(); json.dump(gj, open(f"{OUT}/gulp_js.json", "w"), indent=1); print("gulp done", time.time() - t0, flush=True)
    keys = list(SNAP)
    jobs = []
    for k in range(N_LAYER + 1):
        for a in keys:
            for b in keys:
                if a == b or a[0] == b[0] or a[1] == b[1]:   # self, same-opt cross-seed, cross-opt same-seed
                    if a[0] != b[0] and a[1] != b[1]: continue
                    jobs.append((a, b, k))
    with Pool(4) as p:
        pr = p.map(probe_job, keys); json.dump(pr, open(f"{OUT}/probes.json", "w"), indent=1); print("probes done", time.time() - t0, flush=True)
        if os.environ.get("NOSTITCH"): return
        st = p.map(stitch_job, jobs, chunksize=1); json.dump(st, open(f"{OUT}/stitch.json", "w"), indent=1)
    print("all done", time.time() - t0, flush=True)

if __name__ == "__main__": main()
