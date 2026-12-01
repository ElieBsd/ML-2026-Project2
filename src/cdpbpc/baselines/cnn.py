"""Small convolutional network trained on real fakes. ORACLE reference only.

Like the logistic regression of cdpbpc.baselines.supervised, it assumes fakes are known,
which a defender does not have. It is never a fake-free method.

Input of an image (make_input): three maps of its interior symbols,
- the template t (0 / 1),
- the misread symbols t != x, exactly the flips counted by cdpbpc.counts.image_counts,
- the codebook probability P_b(omega) of the 3x3 pattern of each symbol, with the
  codebook of the condition the image comes from.
So what is expected of originals comes from the originals of that condition, and only
the weights of the network come from the fakes.

Network (CNN): five 3x3 convolutions with ReLU, two 2x2 max-poolings, global average
pooling and one linear output, the log-odds of fake. No batch normalization, no dropout,
no augmentation. The global average makes it a flip rate weighted by a learned function
of the neighbourhood, whatever the image size (Indigo 226 x 226 symbols, Scantrust 50 x 50).

Training (train_cnn): balanced binary cross-entropy (pos_weight = originals / fakes),
AdamW, batches of 32 images, early stopping on the balanced log-loss of one fold of
five grouped by template; the weights of the best epoch are kept (no refit on all the
data). CPU only, deterministic algorithms, a fixed number of threads: the same run on the
same machine gives the same scores bit for bit. A time limit can stop training between
two epochs (stop, Paused): the network is then abandoned.
"""

import hashlib
import random
import time

import numpy as np
import torch
from torch import nn

from cdpbpc.baselines.supervised import grouped_folds
from cdpbpc.patterns import N_PATTERNS, interior, pattern_index

# widths of convolutions 1-2, 3-4 and 5
VARIANTS = {"S8": (8, 16, 32), "S16": (16, 32, 64), "S32": (32, 64, 128)}
SCORE_BATCH = 64


class Paused(Exception):
    """Training stopped on request (a time limit): the network is abandoned, not saved."""


def make_input(t: np.ndarray, x: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Input maps of images. t, x: (B, s, s) template and binarized print, 1 = white;
    P: (512,) codebook. Returns (B, 3, s-2, s-2) float32: t, t != x, P[pattern of t]."""
    t = np.asarray(t)
    x = np.asarray(x)
    P = np.asarray(P, dtype=np.float64)
    if t.ndim != 3 or t.shape != x.shape or t.shape[1] != t.shape[2]:
        raise ValueError(f"expected two (B, s, s) arrays, got {t.shape} and {x.shape}")
    if t.size and (t.max() > 1 or x.max() > 1 or t.min() < 0 or x.min() < 0):
        raise ValueError("templates and binarized prints must be 0/1")
    if P.shape != (N_PATTERNS,) or not ((P >= 0) & (P <= 1)).all():
        raise ValueError(f"expected a ({N_PATTERNS},) codebook of probabilities")
    out = np.empty((len(t), 3, t.shape[1] - 2, t.shape[2] - 2), dtype=np.float32)
    out[:, 0] = interior(t)
    out[:, 1] = interior(t != x)
    out[:, 2] = P[pattern_index(t)]
    return out


class CNN(nn.Module):
    """Fully convolutional network; widths (w1, w2, w3). Input (B, 3, H, W), output (B,)."""

    def __init__(self, widths):
        super().__init__()
        w1, w2, w3 = widths
        self.features = nn.Sequential(
            nn.Conv2d(3, w1, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(w1, w1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(w1, w2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(w2, w2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(w2, w3, 3, padding=1),
            nn.ReLU(),
        )
        self.out = nn.Linear(w3, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.out(self.features(X).mean(dim=(2, 3))).squeeze(1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_seed(
    seed: int, condition: str, types, train_templates, variant: str, replicate: int = 0
) -> int:
    """Seed of one model, a function of what it is trained on, not of the order of the runs.

    train_templates: template ids (any order). replicate: index of the training run of the
    same network (0, 1, 2, ...); replicate 0 has the seed of a single run. Returns an int
    in [0, 2^32).
    """
    ids = ",".join(str(int(i)) for i in np.sort(np.asarray(train_templates)))
    text = f"{seed}|{condition}|{','.join(types)}|{ids}|{variant}"
    if replicate:
        text += f"|{int(replicate)}"
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)


def pos_weight(y) -> float:
    """Weight of fakes in the loss, n originals / n fakes: both classes weigh the same."""
    y = np.asarray(y)
    n_fake = int((y == 1).sum())
    n_orig = int((y == 0).sum())
    if n_fake == 0 or n_orig == 0:
        raise ValueError("need both originals and fakes")
    return n_orig / n_fake


def balanced_log_loss(y, logits) -> float:
    """Log-loss of sigmoid(logits), each class weighing half (one class only: plain mean).

    Same value as sklearn log_loss with compute_sample_weight("balanced", y).
    """
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    # -log sigmoid(z) for fakes, -log(1 - sigmoid(z)) for originals, computed stably
    loss = np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z))
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return float(loss.mean())
    w = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))
    return float((w * loss).sum() / w.sum())


def validation_split(y, groups, n_splits: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(fit, validation) indices: the first fold of n_splits grouped by template."""
    return grouped_folds(y, groups, n_splits, seed)[0]


def _logits(model: nn.Module, t, x, P, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(t), batch_size):
            X = torch.from_numpy(make_input(t[i : i + batch_size], x[i : i + batch_size], P))
            out.append(model(X).numpy().astype(np.float64))
    return np.concatenate(out) if out else np.zeros(0)


def cnn_scores(model: nn.Module, t, x, P, batch_size: int = SCORE_BATCH) -> np.ndarray:
    """ORACLE score: log-odds of fake given by the network; large = suspect. (N,) float64.

    t, x: (N, s, s) templates and binarized prints; P: (512,) codebook of their condition.
    """
    return _logits(model, np.asarray(t), np.asarray(x), P, batch_size)


def _setup(seed: int, threads: int) -> np.random.Generator:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    random.seed(seed)
    return np.random.default_rng(seed)


def train_cnn(
    t, x, P, y, groups, widths, seed: int, cfg: dict, stop=None
) -> tuple[nn.Module, dict]:
    """ORACLE. Network trained to tell fakes (y = 1) from originals (y = 0).

    t, x: (N, s, s) templates and binarized prints of the training images, P: (512,)
    codebook of their condition; groups: (N,) template of each image. cfg: lr,
    weight_decay, batch_size, max_epochs, patience, val_folds, device (cpu only), threads.
    stop: called between two epochs; when it returns True, training stops with Paused.
    Returns the model with the weights of its best validation epoch, and what happened.
    """
    if cfg["device"] != "cpu":
        raise ValueError(f"device must be cpu (deterministic runs), got {cfg['device']!r}")
    start = time.time()
    t, x = np.asarray(t), np.asarray(x)
    y, groups = np.asarray(y), np.asarray(groups)
    if not (len(t) == len(x) == len(y) == len(groups)):
        raise ValueError("t, x, y and groups must have one entry per image")
    rng = _setup(seed, cfg["threads"])
    fit, val = validation_split(y, groups, cfg["val_folds"], seed)
    model = CNN(widths)
    pw = pos_weight(y[fit])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    target = torch.from_numpy(y.astype(np.float32))
    best, best_epoch, best_state, history = np.inf, 0, None, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        if epoch > 1 and stop is not None and stop():
            raise Paused
        model.train()
        order = fit[rng.permutation(len(fit))]
        for i in range(0, len(order), cfg["batch_size"]):
            b = order[i : i + cfg["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(torch.from_numpy(make_input(t[b], x[b], P))), target[b])
            loss.backward()
            opt.step()
        v = balanced_log_loss(y[val], _logits(model, t[val], x[val], P, SCORE_BATCH))
        history.append(v)
        if v < best:
            best, best_epoch = v, epoch
            best_state = {k: w.detach().clone() for k, w in model.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "seed": int(seed),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "val_loss": float(best),
        "val_history": [float(v) for v in history],
        "n_params": n_params(model),
        "pos_weight": float(pw),
        "n_fit": len(fit),
        "n_val": len(val),
        "fit_index": fit,
        "val_index": val,
        "seconds": round(time.time() - start, 1),
    }
    return model, info
