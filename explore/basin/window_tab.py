"""For each base variant and pulse: barrier vs unpulsed (K=25/100/400) against pulse start,
with the base run's loss and distance moved from init at the pulse start."""
import glob

import torch

for pulse in ("sgd", "muon", "adam"):
    print(f"\n=== pulse {pulse} ===")
    for f in sorted(glob.glob(f"explore/out/pulse_mlp_b*_{pulse}_*.pt")):
        out = torch.load(f, weights_only=False)
        r0 = out[0]
        print(f"base lr {r0['base_lr']} warmup {r0['warmup']} (unpulsed: {r0['base_steps']} steps)")
        print("     t  loss_t  moved   K=25  K=100  K=400")
        for t in sorted({r["t"] for r in out}):
            row = {r["K"]: r for r in out if r["t"] == t}
            any_r = next(iter(row.values()))
            print(f"  {t:4d}  {any_r['loss_t']:.3f}  {any_r['moved_t']:5.2f}  " + "  ".join(f"{row[K]['vs_base']:.3f}" if K in row else "  -  " for K in (25, 100, 400)))
