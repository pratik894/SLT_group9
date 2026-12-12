# Can a learned controller make a mix of optimizers train?

A one-hour extension of the alternating-optimizer experiment (`p46/alternate.py`). Rough code,
kept so that the numbers can be traced. The CNN, all four optimizers at their full learning
rates, stale states (an optimizer's state only changes when it takes a step). At every step a
policy decides which optimizer acts:

- **random**: a uniformly random optimizer.
- **predictor**: with probability 0.1 a random optimizer, otherwise the one a small MLP rates
  best. The MLP sees summaries of the four optimizer states (how long each has been idle, how
  its momentum is aligned with the current gradient and with the last weight update, its size)
  and predicts, for each optimizer, the drop of the loss on 1000 fixed training images over
  the next 1 or 5 steps. It is trained while the network trains.
- **blind**: the predictor without its inputs, so all it can learn is a fixed preference.
- **must switch**: the same, but the optimizer of the last step is excluded.

    python -m explore.predictor.run predictor 5 3 10000    # policy, horizon, data orders, step limit

Three data orders each, at most 10,000 steps (20,000 in `alternate.py`); outputs in `out/`.

| Who takes each step | Reached train loss 0.5 | Steps | Test loss | Steps on which the optimizer changes |
| --- | --- | --- | --- | --- |
| Random optimizer | 3 of 3 | 1,860 to 2,200 | 0.82 to 0.87 | 75% |
| Predictor, 1-step reward | 2 of 3 | 1,180 and 1,780 | 0.79 to 0.80 | 27% |
| Predictor, 5-step reward | 3 of 3 | 1,120 to 2,720 | 0.77 to 0.86 | 29% |
| Blind predictor, 5-step reward | 3 of 3 | 1,080 to 2,520 | 0.74 to 0.82 | 14% |
| Must switch, random | 3 of 3 | 2,580 to 3,080 | 0.87 to 0.93 | 100% |
| Must switch, predictor, 1-step reward | 0 of 3 | | | 100% |
| Must switch, predictor, 5-step reward | 3 of 3 | 3,400 to 7,220 | 0.93 to 0.99 | 100% |

The optimizers alone need 900 to 2,600 steps and reach test losses of 0.79 to 0.86.

- **A random choice already trains.** The failures of `alternate.py` therefore belong to the
  strict alternation of two optimizers, not to mixing optimizers with stale states as such.
- **The predictor mostly learns not to switch.** It gives one optimizer 85 to 90% of the steps
  (92.5% is the most its random steps allow). The blind predictor does the same and is as fast,
  so there is no evidence here that the optimizer states help. One predictor run (1-step
  reward) reached loss 0.62 after 1000 steps, jumped to 1.5 and did not recover.
- **Forced to switch, it does worse than random.** With the 1-step reward it alternates between
  Lion and Muon (about 45% of the steps each), the kind of two-optimizer alternation that fails
  in `alternate.py`, and never reaches the end loss. With the 5-step reward it does, in about
  5,000 steps against 2,800 for random switching.

The spread across the three data orders is as large as the differences between the first four
rows, and the predictor is a single untuned design.
