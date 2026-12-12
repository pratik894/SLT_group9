# Can a learned controller make a mix of optimizers train?

A quick extension of the alternating-optimizer experiment (`p46/alternate.py`). Rough code,
kept so that the numbers can be traced. The CNN, the four optimizers with stale states (an
optimizer's state only changes when it takes a step), at 1, 2 and 4 times the learning rates of
`alternate.py`. At every step a policy decides which optimizer acts:

- **one optimizer alone**: the usual run, as a reference.
- **random**: a uniformly random optimizer.
- **predictor**: with probability 0.1 a random optimizer, otherwise the one a small MLP rates
  best. The MLP sees summaries of the four optimizer states (how long each has been idle, how
  its momentum is aligned with the current gradient and with the last weight update, its size)
  and predicts, for each optimizer, the drop of the loss on 1000 fixed training images over
  the next 1 or 5 steps. It is trained by Adam while the network trains.
- **blind**: the predictor without its inputs, so all it can learn is a fixed preference.
- **self**: the predictor is trained, instead of by Adam, by its own instances of the four
  optimizers, and takes each of its own steps with the one it currently rates best for the
  network.
- **self, validated**: the same, but for its own step it looks at the states of its own four
  optimizers and uses the one it rates best for those. It only learns from the network's steps,
  so its own states are inputs it was never trained on.
- **must switch**: the optimizer of the last step is excluded.

    python -m explore.predictor.run predictor 5 3 10000 2   # policy, horizon, data orders, step limit, LR factor
    python -m explore.predictor.selfonly predictor 5 3 10000

Three data orders each (two at 4x), at most 10,000 steps (20,000 in `alternate.py`); outputs in
`out/`. A cell is the number of runs that reached train loss 0.5 and their steps.

| Who takes each step | 1x LR | 2x LR | 4x LR |
| --- | --- | --- | --- |
| SGD alone | (2,593) | 3 of 3: 1,960 to 2,040 | 2 of 2: 6,600 to 7,300 |
| Adam alone | (1,607) | 3 of 3: 4,380 to 4,740 | 0 of 2 |
| Lion alone | (1,920) | 3 of 3: 1,880 to 2,000 | 0 of 2 |
| Muon alone | (907) | 3 of 3: 4,200 to 6,180 | 0 of 2 |
| Random | 3 of 3: 1,860 to 2,200 | 0 of 3 | 0 of 2 |
| Blind predictor, 5-step reward | 3 of 3: 1,080 to 2,520 | 3 of 3: 2,160 to 3,400 | 0 of 2 |
| Predictor, 1-step reward | 2 of 3: 1,180 and 1,780 | 2 of 3: 2,900 and 3,720 | 0 of 2 |
| Predictor, 5-step reward | 3 of 3: 1,120 to 2,720 | 3 of 3: 2,200 to 5,660 | 0 of 2 |
| Self, 1-step reward | 2 of 3: 1,820 and 2,060 | 3 of 3: 2,040 to 4,080 | 0 of 2 |
| Self, 5-step reward | 3 of 3: 1,380 to 2,380 | 2 of 3: 4,860 and 5,420 | 0 of 2 |
| Self, validated, 1-step reward | 3 of 3: 1,220 to 8,120 | 3 of 3: 2,720 to 3,580 | 0 of 2 |
| Self, validated, 5-step reward | 3 of 3: 1,400 to 2,860 | 1 of 3: 5,720 | 0 of 2 |
| Must switch, random | 3 of 3: 2,580 to 3,080 | 0 of 3 | 0 of 2 |
| Must switch, predictor, 1-step reward | 0 of 3 | 0 of 3 | 0 of 2 |
| Must switch, predictor, 5-step reward | 3 of 3: 3,400 to 7,220 | 0 of 3 | 0 of 2 |
| Must switch, self, 1-step reward | 0 of 3 | 0 of 3 | 0 of 2 |
| Must switch, self, 5-step reward | 3 of 3: 2,720 to 4,640 | 0 of 3 | 0 of 2 |

In brackets: the mean of `alternate.py` (20,000-step limit), not rerun here.

- **At 1x a random choice already trains.** The failures of `alternate.py` therefore belong to
  the strict alternation of two optimizers, not to mixing optimizers with stale states as such.
- **At 2x a random choice no longer trains, and the predictor mostly does.** Random runs stall
  at a train loss of 0.72 to 0.75; 14 of the 18 predictor runs that may repeat an optimizer
  reach 0.5.
- **It does so by staying with one optimizer, and is no better than that optimizer alone.** The
  predictor gives one optimizer, mostly Lion, about 80 to 90% of the steps. The blind predictor
  does the same and reaches the end loss in all runs, so there is no evidence that the
  optimizer states help. SGD or Lion alone are faster (about 2,000 steps) and end at a lower
  test loss (0.84 to 0.88 against 0.92 to 1.15).
- **At 4x nothing trains but SGD alone.** Random runs stay at chance (train loss 2.0 to 2.3).
  The predictors with the 1-step reward stay with Lion and end at 0.93 to 1.16, where Lion alone
  ends at 0.66; they never settle on SGD, the one optimizer that reaches the end loss.
- **Forced to switch, the predictor is never better than a random switch.** With the 1-step
  reward it alternates between two optimizers (Lion and Muon, about 45% of the steps each), the
  kind of alternation that fails in `alternate.py`.
- **Training the predictor with its own choices does not break it.** In none of the runs did the
  predictor's own training diverge, and the network trains about as often as with the
  Adam-trained predictor, also when the predictor picks its own optimizer from states it was
  never trained on.

## Without a network (`selfonly.py`)

The predictor trains only itself: it picks the optimizer for its own next step from the states
of its own optimizers, and learns from the drops of its own loss that follow. 10,000 steps,
three runs each.

- With the 1-step reward all three runs train (the loss on its own examples falls from about 4
  to 0.05 to 0.15), giving Lion 63 to 75% of the steps and Adam 15 to 28%.
- With the 5-step reward two runs train and one diverges at step 3,293.
- With a random optimizer at every step, or one optimizer alone (5-step reward), all runs train.

The losses are not comparable between policies, because every run generates its own targets.

The spread across data orders is large compared with most differences between predictor
variants, and the predictor is a single untuned design.
