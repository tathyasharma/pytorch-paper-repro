# Notes: explaining this project

## In 30 seconds

I rebuilt the setup of the Grokking paper from scratch in PyTorch and ran a smaller version
on my laptop. I saw the first half of the effect: the model memorized its training data
quickly, and only much later started to get unseen examples right. I stopped before any
full jump to near 100%, so this is a partial reproduction.

## What the paper claims

- Give a small transformer half of a division table (mod 97). It memorizes that half fast.
- For a long time it does badly on the other half. Then, after many more steps, it gets
  nearly all of it right. That late jump is called grokking.
- Weight decay helps the model generalize from less data.
- With less training data, generalizing takes many more steps.

## What each file does

**`model.py`**: the transformer. Input is four tokens: `x`, `/`, `y`, `=`. The model predicts
the answer at the `=` token. Attention lets tokens share information, and the causal mask
stops a token from seeing later ones. It has 2 layers, width 128 and 4 heads, with about
400,000 parameters outside the embeddings, like the paper.

**`train.py`**: builds all 9,312 equations, splits them in half using a seed, and trains. It
logs accuracy at steps about 5% apart, because the effect is spread over a log scale.
Division is built backwards: if `c / y` equals `x`, then `x` times `y` equals `c`. The code
picks the answer `c` and computes `x = c * y mod 97`.

**`eval.py`**: reads the logs, finds when each run reached 99%, and draws the figure. If a
checkpoint is there, it also re-scores it and checks that it matches the log.

**`tests/`**: 9 checks for mistakes that could fake the result. The main ones: no equation is
in both halves, the division answers are right, and attention cannot see the future.

## What the key numbers mean

**No weight decay**
- Training reached 99% at step 1,289, with validation at 2.51289%. That is memorizing:
  guessing would give about 1%.
- By step 77,146 validation was 17.1177% and still rising. It had started to generalize,
  but slowly.

**Weight decay 1**
- Training reached 99% at step 2,423 and validation at step 8,186.
- When training reached 99%, validation was already at 95.2105%. They rose almost together,
  so this run is not a good example of grokking.
- It was unstable. The best validation was 99.957%, but it kept collapsing and ended at
  13.3376%. Training accuracy fell too, so the model was losing what it had learned. That
  is different from overfitting, where training accuracy stays high.

**What weight decay is**: every step also shrinks the weights a little. That makes it harder
to keep a large memorized solution and favors simpler ones. I did not test that here.

## What I did NOT reproduce

- The main result: validation jumping to near 100% long after memorization. The paper's run
  needed close to 1,000,000 steps. Mine was stopped after 77,146.
- The curve showing that less data means a longer wait. Those runs never started.
- Results over several seeds. I have one seed per setting, so I cannot say how typical
  these runs are.
- The paper's other tasks, optimizer comparisons and embedding plots.

## Questions I might get

**Why stop early?** Compute. The full plan needed an estimated 11 to 13 more hours on my
laptop, so I stopped and reported what I had.

**Why was weight decay 1 unstable?** I do not know. I applied weight decay to every parameter,
including LayerNorm and biases, and used a fixed learning rate. I would test those first:
exclude LayerNorm and biases, and try a lower learning rate or smaller weight decay.

**How do you know validation accuracy is not leakage?** The two halves share no equations, and
a test checks this.

**What would you do next?** Use a GPU, run without weight decay to 1,000,000 steps, fix the
instability, then run several seeds for each amount of training data.
