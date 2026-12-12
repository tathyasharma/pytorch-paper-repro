# Grokking in PyTorch: a reduced-compute, partial reproduction

Paper: [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177)
(Power, Burda, Edwards, Babuschkin, Misra, 2022).

The paper trains a small transformer to fill in the table for `x / y mod 97`. The model
memorizes its training equations quickly. Much later, validation accuracy on equations it
has never seen climbs to near 100%. The paper calls this late jump "grokking".

**This is a reduced-compute reproduction on a laptop CPU, and I stopped the runs early.**
Two of eight planned runs were trained, with one seed each. Neither reached its
100,000-step limit. The paper's main result, validation accuracy jumping to near 100%
long after memorization, was **not** reproduced. What the runs do show is below.

## Results

Both runs: `x / y mod 97`, 50% of the 9,312 equations for training (4,656), the other
4,656 for validation, seed 0. Accuracies are the logged values, not rounded up.

| | No weight decay (Adam) | Weight decay 1 (AdamW) |
|---|---|---|
| Planned steps | 100,000 | 100,000 |
| Last logged step (runs stopped by hand soon after) | 77,146 | 77,146 |
| Training accuracy first at 99% or more | step 1,289 | step 2,423 |
| Validation accuracy at that same step | 2.51289% | 95.2105% |
| Validation accuracy first at 99% or more | never | step 8,186 |
| Best validation accuracy | 17.1177% (step 77,146) | 99.957% (step 40,917) |
| Final training accuracy | 99.9141% | 27.8995% |
| Final validation accuracy | 17.1177% | 13.3376% |

![Accuracy curves for both runs](results/grokking.png)

Accuracy was measured at steps spaced about 5% apart, so "first at 99%" means the first
*measured* step at or above 99%. The true first crossing may be slightly earlier.

### No weight decay: memorization, then a slow rise

Training accuracy passed 99% at step 1,289 while validation was at 2.51289% (random
guessing over 97 answers is about 1%). Validation then rose slowly: 3.56529% at step 9,948,
10.3093% at step 49,733, and 17.1177% at step 77,146. It was still rising when I stopped.
This shows generalization starting well after memorization, but not the jump to near 100%.

### Weight decay 1: high validation accuracy, but unstable

- Validation reached 99.1838% at step 8,186.
- It did not hold. In the 46 measurements after that step, validation was at 99% or more
  in 6, below 90% in 29, and below 50% in 14.
- The swings had already started before that: validation was 95.2105% at step 2,423 and
  28.5223% at step 2,544. It repeatedly collapsed and recovered up to step 45,110. At step 47,365 it fell to
  0.880584%, and it stayed below 27% in every later measurement.
- Training accuracy fell at the same times, so this is unstable training and not overfitting.
- This run does not show a long grokking delay: when training first passed 99%, validation
  was already at 95.2105%.

I did not test what causes the instability.

## Compared with the paper

| | Paper | Here |
|---|---|---|
| No weight decay: training accuracy | close to perfect in under 10^3 steps | 99% or more at step 1,289 |
| No weight decay: validation accuracy | little sign of generalization until 10^5 steps, close to perfect near 10^6 | 17.1177% at step 77,146, run stopped |
| No weight decay: step budget | 10^6 | 100,000 planned, 77,146 logged |
| Weight decay 1, 50% data: best validation accuracy within 10^5 steps | about 100%, mean of 3 seeds (read off Figure 2, right) | 99.957%, 1 seed, then collapsed |
| Seeds | 3 for most experiments, 7 for the data-fraction curve | 1 |
| Less data means slower generalization (Figure 1, center) | shown on the group S5 | not run |

One seed per setting is not enough to say how typical these curves are.

The paper gives the model size (2 layers, width 128, 4 heads), the optimizer settings and
the batch size, and I used those. It does not spell out every detail. I chose sinusoidal
positions, ReLU, LayerNorm after each residual addition, and weight decay on every
parameter. These choices may differ from the authors' code.

### Planned but not run

Six runs never started: weight decay 1 at 50% data with seeds 1 and 2, and weight decay 1
at 30%, 40%, 60% and 70% data.

## Files

- `model.py`: the transformer, with attention written by hand
- `train.py`: the equation table, the train/validation split and the training loop
- `eval.py`: reads the logs, prints the table and draws the figure
- `tests/`: checks for data leakage, wrong answers and attention seeing the future
- `results/*/metrics.csv`: the raw log for each run
- `NOTES.md`: a plain-language explanation of the project

Checkpoints are not included. Before they were deleted, `eval.py` re-scored both, and they
matched the final validation accuracy in the logs.

## Run it

```
pip install -r requirements.txt
python -m pytest
python eval.py
```

`eval.py` rebuilds the table and figure from the committed logs, with no training needed.

To train the two runs again (each took close to 3 hours to reach step 77,146, with both
running at once on an Intel i5-1334U):

```
python train.py --name wd0_frac50_seed0 --train-frac 0.5 --weight-decay 0 --seed 0
python train.py --name wd1_frac50_seed0 --train-frac 0.5 --weight-decay 1 --seed 0
```
