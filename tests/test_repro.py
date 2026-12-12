"""Checks aimed at the mistakes that could fake or hide a grokking result."""

import torch
import torch.nn.functional as F

from eval import first_step_at, summarize
from model import Transformer
from train import EQUALS, OP, P, VOCAB_SIZE, division_table, minibatches, next_eval, parse_args, split, train


def test_table_is_complete_and_correct():
    inputs, answers = division_table()
    x, op, y, eq = inputs.T
    assert len(inputs) == P * (P - 1)
    assert len({(a, b) for a, b in zip(x.tolist(), y.tolist())}) == P * (P - 1)
    assert (y != 0).all() and (op == OP).all() and (eq == EQUALS).all()
    # Independent check: divide using Python's modular inverse.
    for a, b, c in list(zip(x.tolist(), y.tolist(), answers.tolist()))[::37]:
        assert a * pow(b, -1, P) % P == c


def test_split_has_no_leakage_and_is_repeatable():
    inputs, answers = division_table()
    (train_x, _), (val_x, _) = split(inputs, answers, 0.5, seed=3)
    train_rows, val_rows = set(map(tuple, train_x.tolist())), set(map(tuple, val_x.tolist()))
    assert not train_rows & val_rows
    assert len(train_rows | val_rows) == len(inputs)
    assert len(train_x) == 4656
    assert torch.equal(train_x, split(inputs, answers, 0.5, seed=3)[0][0])
    assert not torch.equal(train_x, split(inputs, answers, 0.5, seed=4)[0][0])


def test_minibatches_only_use_training_rows():
    train_set, _ = split(*division_table(), 0.3, seed=0)
    allowed = set(map(tuple, train_set[0].tolist()))
    stream = minibatches(train_set, 512, torch.Generator().manual_seed(0))
    for _ in range(12):
        x, c = next(stream)
        assert len(x) == 512
        assert set(map(tuple, x.tolist())) <= allowed
        assert torch.equal((c * x[:, 2]) % P, x[:, 0])


def test_model_shape_and_paper_parameter_count():
    model = Transformer(VOCAB_SIZE)
    assert model(torch.zeros(3, 4, dtype=torch.long)).shape == (3, 4, VOCAB_SIZE)
    assert 3.5e5 < model.core_parameter_count() < 4.5e5  # paper: about 4e5


def test_attention_cannot_see_the_future():
    torch.manual_seed(0)
    model = Transformer(VOCAB_SIZE).eval()
    tokens = torch.randint(0, VOCAB_SIZE, (2, 4))
    changed = tokens.clone()
    changed[:, 3] = (changed[:, 3] + 1) % VOCAB_SIZE
    before, after = model(tokens), model(changed)
    assert torch.allclose(before[:, :3], after[:, :3], atol=1e-6)
    assert not torch.allclose(before[:, 3], after[:, 3], atol=1e-3)


def test_model_can_memorize_a_small_batch():
    torch.manual_seed(0)
    inputs, answers = division_table()
    pick = torch.randperm(len(inputs))[:32]
    model = Transformer(VOCAB_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(150):
        loss = F.cross_entropy(model(inputs[pick])[:, -1], answers[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert (model(inputs[pick])[:, -1].argmax(-1) == answers[pick]).all()


def test_schedule_and_threshold_helpers():
    steps = [1]
    while steps[-1] < 1000:
        steps.append(next_eval(steps[-1]))
    assert all(b > a for a, b in zip(steps, steps[1:]))
    rows = [{"step": 1, "val_acc": 0.5}, {"step": 2, "val_acc": 0.99}, {"step": 3, "val_acc": 1.0}]
    assert first_step_at(rows, "val_acc") == 2
    assert first_step_at(rows[:1], "val_acc") is None


def test_saved_checkpoint_reproduces_logged_accuracy(tmp_path):
    train(parse_args(["--name", "tiny", "--steps", "3", "--out", str(tmp_path)]))
    result = summarize(tmp_path / "tiny")  # raises if checkpoint and log disagree
    assert result["last_step"] == 3 and result["checkpoint_verified"]


def test_summary_works_without_local_only_files(tmp_path):
    train(parse_args(["--name", "wd1_frac30_seed2", "--train-frac", "0.3", "--seed", "2",
                      "--steps", "3", "--out", str(tmp_path)]))
    folder = tmp_path / "wd1_frac30_seed2"
    full = summarize(folder, use_checkpoint=False)
    (folder / "config.json").unlink()
    (folder / "model.pt").unlink()
    assert {**summarize(folder), "minutes": None} == {**full, "minutes": None}
