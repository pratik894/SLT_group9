# Why is Adam the outlier?

Exploratory scripts behind two questions about the first versions of two figures: why finishing
with Adam raised the test loss in the CNN switching experiment (S2), and why Adam's pulses
changed the basin for longest, on the ResNet at any time (H2). Both turned out to come from how
the experiments were set up, and both experiments were changed and rerun (last section). Rough
code, kept so that the numbers can be traced. Run
from the repo root, e.g. `python -m explore.adam.pulse cnn 3 100 400`, with CIFAR-10 in
`data/cifar10`. Raw outputs are in `out/`.

| Script | Question |
| --- | --- |
| `anatomy.py` | What does a 100-step pulse of each optimizer do to the weights: how far, in which direction, to which tensors? |
| `pulse.py` | Which change to the Adam pulse removes its effect on the basin: a warm state, an LR ramp, a lower LR, or one second moment per tensor? |
| `testloss.py` | Is the higher test loss after Adam in the path or in the jitter around it? |
| `common.py` | An Adam with an optional per-tensor second moment |

## Pulses: a cold-start kick

A pulse starts its optimizer with empty state at full LR. With bias correction, Adam's first
steps are then of full size in every coordinate, and about half of the weight change of a
100-step pulse happens in its first 10 steps (`out/adam_pulse_*.log`, column "first 10 steps").

Barrier between the pulsed and the unpulsed SGD run, 100-step pulse of Adam:

| Variant of the pulse | CNN, step 100 | CNN, step 400 | ResNet, step 400 | ResNet, step 1600 |
| --- | --- | --- | --- | --- |
| fresh state, full LR at once (`basin.py` at the time) | 0.54 | 0.13 | 1.77 | 1.01 |
| state that has followed the SGD run up to the pulse | 0.12 | 0.03 | 0.05 | 0.00 |
| fresh state, LR ramped over 50 steps | 0.08 | 0.01 | 0.02 | 0.00 |
| fresh state, a third of the LR | 0.05 | 0.00 | 0.00 | 0.00 |
| fresh state, one second moment per tensor | 0.45 | 0.07 | 1.77 | 2.13 |

So it is the cold start, not the per-coordinate scaling. On the ResNet the cold-started pulse
moves the weights by 14 when the whole SGD run has moved 8 from the init by step 1600, in a
direction unrelated to SGD's (cosine 0.04), and raises the train loss from 1.1 to 1.7; with a
warm state it moves them by 5.6. The ResNet's Adam pulse LR (6e-3) is twice the CNN's and the
ResNet moves less from its init, which is why the same kick is so much worse there.

CNN: three data orders per cell; ResNet: two.

## Test loss: jitter, not a different path

CNN, three data orders, every run stopped at train loss 0.5 (`out/adam_testloss.log`).

- The gap is real at equal loss on training images that are not in the monitor set, so it is
  not an artifact of the stopping rule.
- It follows the LR, for every optimizer: Adam at half its fastest LR 0.816, at its fastest
  0.858; SGD at 0.67x 0.795, at 1.33x 0.865. In the switching experiment Adam ran at its fastest
  LR and SGD and Lion at two thirds of theirs.
- It sits in the jitter around the path. For the running average of the weights (EMA over about
  100 steps), the test loss at equal train loss (0.55 on fresh training images) is 0.750 for
  Adam at its fastest LR, 0.752 at half of it, 0.746 and 0.753 for SGD at the two LRs and 0.750
  for Lion, against 0.79 to 0.89 for the weights themselves. Muon's average is a little better
  (0.72 to 0.74).
- Lowering Adam's LR tenfold for the last stretch (from train loss 0.6) gives a test loss of
  0.774 at train loss 0.5, lower than SGD's, and reaches it sooner.
- One second moment per tensor does not change it (0.858).

## What was changed in the experiments

**An LR ramp at every takeover.** An optimizer that takes over in the middle of a run (a pulse,
the SGD after it, a finisher in the switching experiment) raises its LR linearly over its first
20 steps (`cnn_switch.ramped`). Barrier between the pulsed and the unpulsed SGD run for a 100-step
Adam pulse, in runs where the SGD after the pulse got the same treatment as the pulse
(`out/adam_burn_*.log`, `out/adam_ramp*.log`):

| Variant of the pulse | CNN, step 0 | CNN, step 100 | CNN, step 400 | ResNet, step 0 | ResNet, step 400 | ResNet, step 1600 |
| --- | --- | --- | --- | --- | --- | --- |
| fresh state, full LR at once | 0.48 | 0.62 | 0.17 | | | |
| state burned in on 100 batches at the weights where the pulse starts | 0.35 | 1.06 | 0.66 | 1.81 | 2.47 | 1.81 |
| LR ramped over 10 steps | 0.28 | 0.14 | 0.04 | 0.84 | 0.06 | 0.00 |
| LR ramped over 20 steps (adopted) | 0.21 | 0.12 | 0.02 | 0.93 | 0.03 | 0.00 |
| LR ramped over 50 steps | 0.17 | 0.10 | 0.08 | 0.54 | 0.12 | 0.00 |

Burning the state in at fixed weights, the first thing tried, makes the pulse worse: the second
moments then describe one point and the first steps away from it are still of full size. A ramp
of 20 steps is the shortest that brings a pulse from step 100 on to the level of the other
optimizers' pulses; a pulse at step 0 still changes the basin, as every optimizer's does. The
50-step row is from runs in which the SGD after the pulse was burned in, not ramped.

**Half the fastest LR in the switching experiment.** Every optimizer runs at half of its fastest
LR, on all architectures, where before Adam and Muon ran at their fastest and SGD and Lion at two
thirds of theirs.

After the rerun (`results/basin/*_pulse.json`, `results/cnn_switch/`, `results/switch/`): the
effect of a 100-step Adam pulse is gone by step 800 on all four architectures, as that of Muon's
is; and on the CNN finishing with Adam ends at most 0.01 above finishing with SGD in test loss
(average over the starters), where it ended 0.05 to 0.06 above.
