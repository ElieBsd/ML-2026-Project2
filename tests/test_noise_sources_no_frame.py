import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments package

from cdpbpc.counts import image_counts
from cdpbpc.patterns import N_PATTERNS, pattern_index
from experiments import noise_sources_no_frame as nf

SIDE = 30  # small templates with the 2-symbol black frame; the pattern is 26 x 26


def _templates(n, rng):
    t = np.zeros((n, SIDE, SIDE), np.uint8)
    t[:, nf.FRAME : -nf.FRAME, nf.FRAME : -nf.FRAME] = rng.integers(
        0, 2, (n, SIDE - 2 * nf.FRAME, SIDE - 2 * nf.FRAME)
    )
    return t


def _flip(t, rate, rng):
    """Reads of t with every symbol but the outer ring flipped with probability rate."""
    reads = t.copy()
    flips = rng.random(t.shape) < rate
    flips[..., 0, :] = flips[..., -1, :] = flips[..., :, 0] = flips[..., :, -1] = False
    reads[flips] ^= 1
    return reads


def _images(rng, frame_rate=0.1, pattern_rate=0.1):
    """Synthetic output of scantrust_images: batch_cdp 50 x 50 reads and a pool of 40."""
    t50, t_pool = _templates(50, rng), _templates(40, rng)
    frame = np.zeros((SIDE, SIDE), bool)
    frame[1:-1, 1:-1] = True
    frame[2:-2, 2:-2] = False

    def reads(t):
        r = _flip(t, pattern_rate, rng)
        r[..., frame] = _flip(t, frame_rate, rng)[..., frame]
        return r

    return {
        "t_pool": t_pool,
        "pool_reads": reads(t_pool),
        "t50": t50,
        "reads": reads(np.repeat(t50[:, None], 50, axis=1)),
        "u_read": reads(t50),
    }


def test_cropped_counts_are_the_pattern_counts():
    rng = np.random.default_rng(0)
    t = _templates(4, rng)
    r = _flip(t, 0.2, rng)
    D, L = image_counts(nf.crop(t), nf.crop(r))
    # Reference: patterns of the full template, keeping positions at distance >= 2 only.
    idx = pattern_index(t)[:, 1:-1, 1:-1]
    flipped = (t != r)[:, 2:-2, 2:-2]
    for i in range(len(t)):
        L_ref = np.bincount(idx[i].ravel(), minlength=N_PATTERNS)
        D_ref = np.bincount(idx[i][flipped[i]], minlength=N_PATTERNS)
        assert np.array_equal(L[i], L_ref) and np.array_equal(D[i], D_ref)
    assert L.sum(1).tolist() == [(SIDE - 4) ** 2] * len(t)


def test_frame_check():
    rng = np.random.default_rng(1)
    t = _templates(3, rng)
    nf.check_frame(t)
    bad = t.copy()
    bad[1, 1, 5] = 1  # a white symbol in the frame row at distance 1
    with pytest.raises(ValueError, match="frame"):
        nf.check_frame(bad)
    with pytest.raises(ValueError, match="all black"):
        nf.check_frame(np.zeros_like(t))


def test_flips_in_the_frame_are_not_counted():
    rng = np.random.default_rng(2)
    d = nf.without_frame(_images(rng, frame_rate=0.5, pattern_rate=0.0))
    D, _ = image_counts(d["t_pool"], d["pool_reads"])
    assert D.sum() == 0
    D, _ = image_counts(d["t50"], d["u_read"])
    assert D.sum() == 0


def test_main_writes_both_readings(monkeypatch, tmp_path):
    rng = np.random.default_rng(3)
    images = _images(rng)
    monkeypatch.setattr(nf, "scantrust_images", lambda data_dir, cfg: images)
    monkeypatch.setattr(nf, "ROOT", tmp_path)
    monkeypatch.setattr(nf, "git_state", lambda: "abc")
    config = tmp_path / "c.yaml"
    config.write_text(
        "data_dir: dataset\nseed: 0\nn_null: 2\nn_boot: 3\n"
        "scantrust: {unique_pool: [1, 3500]}\nmap_ring: 1\nmap_ring_with_frame: 2\n"
    )
    assert nf.main(["--config", str(config)]) == 0
    (out,) = (tmp_path / "results").glob("noise_sources_no_frame_*.json")
    res = json.loads(out.read_text())
    assert res["experiment"] == "noise_sources_no_frame" and res["config"]["seed"] == 0
    for key in ("batch", "unique_pool"):
        r = res["scantrust"][key]["image_sd_image_over_binomial"]
        assert set(r) == {"value", "ci", "null"} and len(r["ci"]) == 2
        assert set(res["with_frame_point"][key]) <= set(nf.CHECK_KEYS)
    assert res["scantrust"]["batch"]["n_templates"] == 50
    assert len(res["scantrust"]["batch"]["map_profiles"]["row_profile_pts"]) == SIDE - 4
    # The noisy frame (10 % here, like the pattern) is counted only in the reading with it.
    assert res["with_frame_point"]["batch"]["rho"] != res["scantrust"]["batch"]["rho"]["value"]
