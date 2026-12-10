# Exploratory scripts behind `p46/basin.py`

Rough, one-off scripts from the exploration that led to the basin experiments. They are kept so
that the numbers quoted from them can be traced; they are not cleaned up or maintained. The
findings that held up were re-implemented and rerun in `p46/basin.py`.

Everything here was run before `p46/basin.py` made a pulse, and the SGD after it, raise the LR
over the first 20 steps (see `explore/adam/`). The numbers below that involve pulses come from
pulses that start at full LR and were not rerun.

Run from the repo root with this folder importable as `x2` (as it was named on the servers), e.g.
`python -m x2.soup cnn`, with CIFAR-10 in `data/cifar10`. Raw outputs are in `out/`.

| Script | Question | Now in `p46/basin.py` as |
| --- | --- | --- |
| `kick.py` | Does the first pulse's weight change still matter when applied later? | `kick` |
| `radius.py` | How large a kick does the basin tolerate at each step? | `radius` |
| `warm.py` | Does a longer LR warmup remove the dependence on the data order? | `warmup` |
| `angle.py` | Does the angle at the init predict the barrier (5-seed switching grid)? | `cos` in `lr` and `pulse` |
| `rotate.py` | Does the angle of a rotation about the init, rather than its size, decide whether the basin changes? | not included |
| `soup.py` | When does averaging the weights of forked runs help? | `soups` in `lr` (one variant) |
| `persist.py` | Does a pulse's effect survive much longer training? | not included |
| `layer.py` | Which layer has to be pulsed to change the basin? | not included |
| `pulse.py`, `window_tab.py`, `arch.py`, `lib.py` | First version of the pulse experiment, with other base LRs and warmups | `pulse` |

Results that exist only here:

- **Persistence** (`out/persist_*.log`): with 2.5 to 4 times more training after the usual end
  loss, the barrier between a pulsed and the unpulsed run keeps growing (CNN, 100 steps of SGD at
  step 0: 0.11 at train loss 0.5, 0.32 at 0.15), while runs that differ only in data order stay
  below 0.1.
- **Layers** (`out/layer_*.log`): no single layer is responsible. Pulsing any one layer alone
  changes the basin about as much as pulsing all of them.
- **Soups of forked runs** (`out/soup_*.log`): the average of four children finished by four
  different optimizers is worse than its members when forked at step 0 and better than every
  member when forked late (MLP at step 800: test loss 1.325 against 1.412).
- **Window in loss, not steps** (`out/window_*.log`, MLP): removing the base optimizer's warmup
  closes the window about twice as early in steps, but at the same train loss.
- **Rotations** (`out/rotate_*.log`): rotating the SGD run's displacement from the init towards
  the direction of an early pulse's effect, keeping its length, starts to change the basin at
  about the same angle at every step tested: 45 to 60 degrees on the MLP (steps 100 to 800) and
  the ViT (steps 100 to 1600), and 30 to 45 degrees on the CNN (steps 100 to 1600), while the
  distance from the init grows four to seven times. Rotations towards a random direction are harmless up to 60 to 75 degrees.
