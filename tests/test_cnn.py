import hashlib

import numpy as np
import pytest
import torch
from sklearn.metrics import log_loss
from sklearn.utils.class_weight import compute_sample_weight

from cdpbpc.baselines.cnn import (
    CNN,
    VARIANTS,
    Paused,
    balanced_log_loss,
    cnn_scores,
    make_input,
    model_seed,
    n_params,
    pos_weight,
    train_cnn,
    validation_split,
)
from cdpbpc.counts import image_counts
from cdpbpc.metrics import auc
from cdpbpc.patterns import N_PATTERNS, interior, pattern_index

TRAIN = {
    "lr": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 32,
    "max_epochs": 3,
    "patience": 6,
    "val_folds": 5,
    "device": "cpu",
    "threads": 1,
}


def _codebook(seed):
    r = np.random.default_rng(seed)
    p = r.beta(0.4, 1.2, N_PATTERNS)
    p[:80] = r.uniform(0.0, 0.01, 80)  # reliable patterns, as in real codebooks
    return p


def _prints(t, q, rng):
    """Binarized prints of templates t (N, s, s): each interior symbol flipped with q[pattern]."""
    x = t.copy()
    flip = rng.random(interior(t).shape) < q[pattern_index(t)]
    x[:, 1:-1, 1:-1] ^= flip.astype(np.uint8)
    return x


def _data(seed, n_templates=60, per_template=2, side=24, boost=0.15):
    """Originals and fakes; fakes have more flips on the reliable patterns (P_b < 0.15)."""
    rng = np.random.default_rng(seed)
    P = _codebook(seed)
    tt = rng.integers(0, 2, (n_templates, side, side), dtype=np.uint8)
    groups = np.repeat(np.arange(1, n_templates + 1), per_template)
    t = np.concatenate([tt[groups - 1], tt[groups - 1]])
    xo = _prints(tt[groups - 1], P, rng)
    xf = _prints(tt[groups - 1], np.clip(P + boost * (P < 0.15), 0, 1), rng)
    x = np.concatenate([xo, xf])
    y = np.r_[np.zeros(len(groups)), np.ones(len(groups))]
    return t, x, P, y, np.r_[groups, groups]


# ------------------------------------------------------------------------------- input


def test_make_input_channels_match_the_counts():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, (4, 12, 12), dtype=np.uint8)
    x = _prints(t, np.full(N_PATTERNS, 0.3), rng)
    P = _codebook(0)
    X = make_input(t, x, P)
    assert X.shape == (4, 3, 10, 10) and X.dtype == np.float32
    np.testing.assert_array_equal(X[:, 0], interior(t))
    np.testing.assert_array_equal(X[:, 1], interior(t != x))
    np.testing.assert_allclose(X[:, 2], P[pattern_index(t)].astype(np.float32))
    assert X.min() >= 0 and X.max() <= 1
    # the flips of channel 1 are exactly those counted by image_counts
    D, _ = image_counts(t, x)
    np.testing.assert_array_equal(X[:, 1].sum((1, 2)), D.sum(1))
    # one symbol by hand: the center of the top-left 3x3 block
    w = 2 ** np.arange(8, -1, -1)
    omega = int((t[2, 0:3, 0:3].ravel() * w).sum())
    assert X[2, 2, 0, 0] == np.float32(P[omega])
    assert X[2, 1, 0, 0] == float(t[2, 1, 1] != x[2, 1, 1])


def test_changing_the_codebook_only_changes_channel_2():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, (3, 10, 10), dtype=np.uint8)
    x = _prints(t, np.full(N_PATTERNS, 0.3), rng)
    A, B = make_input(t, x, _codebook(1)), make_input(t, x, _codebook(2))
    np.testing.assert_array_equal(A[:, :2], B[:, :2])
    assert not np.array_equal(A[:, 2], B[:, 2])


def test_make_input_refuses_bad_shapes_and_values():
    t = np.zeros((2, 8, 8), np.uint8)
    with pytest.raises(ValueError):
        make_input(t, np.zeros((2, 8, 9), np.uint8), _codebook(0))
    with pytest.raises(ValueError):
        make_input(t, np.full((2, 8, 8), 2, np.uint8), _codebook(0))
    with pytest.raises(ValueError):
        make_input(t, t, np.zeros(10))


# ------------------------------------------------------------------------ architecture


@pytest.mark.parametrize("variant,count", [("S8", 8969), ("S16", 35217), ("S32", 139553)])
def test_number_of_parameters_and_output_shape(variant, count):
    torch.manual_seed(0)
    model = CNN(VARIANTS[variant])
    assert n_params(model) == count
    rng = np.random.default_rng(0)
    for side in (228, 52):
        t = rng.integers(0, 2, (2, side, side), dtype=np.uint8)
        with torch.no_grad():
            out = model(torch.from_numpy(make_input(t, t, _codebook(0))))
        assert out.shape == (2,)


# ---------------------------------------------------------------------------- training


def test_pos_weight_and_balanced_log_loss():
    y = np.r_[np.zeros(30), np.ones(10)]
    assert pos_weight(y) == pytest.approx(3.0)
    z = np.random.default_rng(0).normal(0, 2, 40)
    p = 1 / (1 + np.exp(-z))
    ref = log_loss(y, p, sample_weight=compute_sample_weight("balanced", y))
    assert balanced_log_loss(y, z) == pytest.approx(ref, rel=1e-9)
    # one class only: plain mean, as in the logistic regression
    assert balanced_log_loss(np.zeros(5), z[:5]) == pytest.approx(
        log_loss(np.zeros(5), p[:5], labels=[0, 1])
    )
    with pytest.raises(ValueError):
        pos_weight(np.zeros(4))


def test_training_uses_the_balanced_positive_weight():
    t, x, P, y, g = _data(2, n_templates=30, per_template=1)
    keep = np.r_[np.ones(30, bool), np.arange(30) % 3 == 0]  # 30 originals, 10 fakes
    _, info = train_cnn(t[keep], x[keep], P, y[keep], g[keep], VARIANTS["S8"], 1, TRAIN)
    yf = y[keep][info["fit_index"]]
    assert info["pos_weight"] == pytest.approx((yf == 0).sum() / (yf == 1).sum())


def test_same_seed_same_scores_bit_for_bit():
    t, x, P, y, g = _data(3)
    m1, i1 = train_cnn(t, x, P, y, g, VARIANTS["S8"], 7, TRAIN)
    m2, i2 = train_cnn(t, x, P, y, g, VARIANTS["S8"], 7, TRAIN)
    m3, _ = train_cnn(t, x, P, y, g, VARIANTS["S8"], 8, TRAIN)
    s1, s2, s3 = (cnn_scores(m, t, x, P) for m in (m1, m2, m3))
    np.testing.assert_array_equal(s1, s2)
    assert i1["val_history"] == i2["val_history"]
    assert not np.array_equal(s1, s3)


def test_scores_are_taken_in_eval_mode_without_gradients():
    t, x, P, y, g = _data(4, n_templates=20)
    model, _ = train_cnn(t, x, P, y, g, VARIANTS["S8"], 0, TRAIN)
    seen = []
    model.register_forward_hook(lambda m, i, o: seen.append((m.training, torch.is_grad_enabled())))
    model.train()
    s = cnn_scores(model, t, x, P, batch_size=16)
    assert s.shape == (len(t),) and s.dtype == np.float64
    assert seen and all(mode == (False, False) for mode in seen)


def test_the_network_learns_where_fakes_flip_and_scores_fakes_higher():
    t, x, P, y, g = _data(5, n_templates=160, per_template=1, side=32)
    tr, te = g <= 120, g > 120
    model, _ = train_cnn(
        t[tr], x[tr], P, y[tr], g[tr], VARIANTS["S8"], 0, {**TRAIN, "max_epochs": 25}
    )
    s = cnn_scores(model, t[te], x[te], P)
    o, f = s[y[te] == 0], s[y[te] == 1]
    assert auc(o, f) > 0.9 and f.mean() > o.mean()


def test_validation_split_is_grouped_by_template():
    t, x, P, y, g = _data(6, n_templates=40, per_template=3)
    fit, val = validation_split(y, g, 5, 11)
    assert np.intersect1d(g[fit], g[val]).size == 0
    assert set(y[fit]) == {0, 1} and len(fit) + len(val) == len(y)
    _, info = train_cnn(t, x, P, y, g, VARIANTS["S8"], 11, TRAIN)
    np.testing.assert_array_equal(info["fit_index"], fit)
    np.testing.assert_array_equal(info["val_index"], val)
    assert info["n_fit"] == len(fit) and info["n_val"] == len(val)


def test_early_stopping_keeps_the_weights_of_the_best_epoch():
    t, x, P, y, g = _data(7, n_templates=40, per_template=1)
    cfg = {**TRAIN, "max_epochs": 30, "patience": 2, "lr": 0.02}  # a fast, noisy run
    model, info = train_cnn(t, x, P, y, g, VARIANTS["S8"], 3, cfg)
    h = info["val_history"]
    assert info["epochs_run"] == len(h) and info["epochs_run"] > info["best_epoch"]
    assert info["val_loss"] == min(h) == h[info["best_epoch"] - 1]
    assert h[-1] > info["val_loss"]  # the last epoch is worse: kept weights must not be its own
    val = info["val_index"]
    again = balanced_log_loss(y[val], cnn_scores(model, t[val], x[val], P))
    assert again == pytest.approx(info["val_loss"], rel=1e-6)


def test_model_seed_depends_on_what_is_trained_not_on_the_call_order():
    a = model_seed(0, "mobile iPhone12Pro", ["EHPI55"], np.array([3, 1, 2]), "S16")
    b = model_seed(0, "scanner HPI55", ["all"], np.array([1, 2]), "S8")
    assert model_seed(0, "scanner HPI55", ["all"], np.array([2, 1]), "S8") == b
    assert model_seed(0, "mobile iPhone12Pro", ["EHPI55"], np.array([1, 2, 3]), "S16") == a
    base = (0, "mobile iPhone12Pro", ["EHPI55"], np.array([1, 2, 3]), "S16")
    for k, other in enumerate((1, "mobile SamsungGN20U", ["EHPI76"], np.array([1, 2]), "S8")):
        changed = list(base)
        changed[k] = other
        assert model_seed(*changed) != a
    assert 0 <= a < 2**32


def test_training_refuses_a_device_other_than_cpu():
    t, x, P, y, g = _data(8, n_templates=10)
    with pytest.raises(ValueError, match="cpu"):
        train_cnn(t, x, P, y, g, VARIANTS["S8"], 0, {**TRAIN, "device": "mps"})


def test_replicate_zero_keeps_the_seed_of_one_run_and_replicates_differ():
    ids = np.array([3, 1, 2])
    text = "0|mobile iPhone12Pro|EHPI55|1,2,3|S16"
    single = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)
    args = (0, "mobile iPhone12Pro", ["EHPI55"], ids, "S16")
    assert model_seed(*args) == single
    assert model_seed(*args, replicate=0) == single
    seeds = [model_seed(*args, replicate=r) for r in (0, 1, 2)]
    assert len(set(seeds)) == 3
    assert [model_seed(*args, replicate=r) for r in (2, 0, 1)] == [seeds[2], seeds[0], seeds[1]]


def test_training_pauses_between_epochs_and_a_silent_stop_changes_nothing():
    t, x, P, y, g = _data(9, n_templates=20)
    calls = []

    def stop():
        calls.append(1)
        return len(calls) >= 2

    with pytest.raises(Paused):
        train_cnn(t, x, P, y, g, VARIANTS["S8"], 0, {**TRAIN, "max_epochs": 5}, stop=stop)
    assert len(calls) == 2  # before epochs 2 and 3, never before the first one
    m1, i1 = train_cnn(t, x, P, y, g, VARIANTS["S8"], 0, TRAIN)
    m2, i2 = train_cnn(t, x, P, y, g, VARIANTS["S8"], 0, TRAIN, stop=lambda: False)
    np.testing.assert_array_equal(cnn_scores(m1, t, x, P), cnn_scores(m2, t, x, P))
    assert i1["val_history"] == i2["val_history"]
