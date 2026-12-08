"""Image effect and position maps of Scantrust originals, without the black frame.

Scantrust templates have a black frame two symbols wide: the rows at distance 0 and 1
from the edge are black in every template, and the random pattern is the 48 x 48 square
in the middle. The noise statistics of noise_sources count every symbol but the outer ring,
so 196 of the 2500 symbols they count on Scantrust are frame. This script redoes the
Scantrust part of noise_sources on the pattern only, with the same functions, unchanged.

How the frame is left out: the outer ring is cropped from every template and every
read before anything is counted. The symbols counted are then those at distance >= 2
from the edge (the pattern), each with the same 3x3 neighbourhood as before. Codebooks
are learned on the pattern only too.

What it writes, for batch_cdp (50 templates x 50 reads) and for the unique originals of
templates 1..3500, as noise_sources does: sigma_image (sd of the flip rate of an image beyond
the binomial noise, over the binomial sd), position-map statistics and profiles, and,
since they come with the same functions, rho, its parts and the two-point correlations.
Each with a 95 % bootstrap interval on templates and the range of 200 draws under the
3x3 model. The same point values with the frame are written next to them, as a check
against noise_sources.

Position maps: the map of the pattern is 48 x 48. With map_ring = 1 its "inner"
statistics use the same positions as the inner statistics of noise_sources (distance >= 3
from the edge, map_ring = 2 on a 50 x 50 map); "all" and the profiles cover the whole
pattern.

No fake is read: only originals (checked in their metadata) and the digital templates.

Usage:
    python -m experiments.noise_sources_no_frame --config configs/noise_sources_no_frame.yaml
Writes results/noise_sources_no_frame_<config hash>.json.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from cdpbpc.diagnostics import map_stats
from cdpbpc.simulate import simulate_counts, simulate_reads
from experiments.noise_sources import (
    BATCH_TEMPLATES,
    TemplateBootstrap,
    batch_prepare,
    batch_stats,
    interval,
    jeffreys,
    map_summary,
    pool_prepare,
    pool_stats,
    scantrust_images,
    with_intervals,
)
from experiments.sanity_checks import _round, git_state

ROOT = Path(__file__).resolve().parents[1]
FRAME = 2  # width of the black frame of Scantrust templates, in symbols
# Point values compared with the frame and without it.
CHECK_KEYS = (
    "image_sd_image_over_binomial",
    "image_sd_total_over_binomial",
    "image_sd_image_pts",
    "image_sd_binomial_pts",
    "map_sd_reliable_inner_pts",
    "map_corr_halves_inner",
    "rho",
)


def check_frame(t: np.ndarray) -> None:
    """Raise unless the rows at distance < FRAME from the edge are black in every template."""
    t = np.asarray(t)
    edge = np.ones(t.shape[-2:], bool)
    edge[FRAME:-FRAME, FRAME:-FRAME] = False
    if t[:, edge].any():
        raise ValueError("some templates have a white symbol in the frame")
    if not t[:, ~edge].any():
        raise ValueError("the pattern inside the frame is all black")


def crop(x: np.ndarray) -> np.ndarray:
    """Drop the outer ring: (..., s, s) -> (..., s-2, s-2)."""
    return x[..., 1:-1, 1:-1]


def without_frame(d: dict) -> dict:
    """The images of scantrust_images with their outer ring cropped (frame check first)."""
    check_frame(d["t50"])
    check_frame(d["t_pool"])
    return {k: np.ascontiguousarray(crop(v)) for k, v in d.items()}


def point_values(d: dict, ring: int) -> dict:
    """Point values of CHECK_KEYS (no bootstrap, no null), for batch_cdp and the pool."""
    pool = pool_prepare(d["t_pool"], d["pool_reads"], ring)
    cbU = jeffreys(pool["D"].sum(0), pool["L"].sum(0))
    b = batch_stats(batch_prepare(d["t50"], d["reads"], d["u_read"], ring), cbU)
    u = pool_stats(pool)
    return {
        "batch": {k: b[k] for k in CHECK_KEYS},
        "unique_pool": {k: u[k] for k in CHECK_KEYS if k in u},
    }


def run(d: dict, n_null: int, n_boot: int, ring: int, rng, log) -> dict:
    """The Scantrust statistics of noise_sources on images d (same steps, same functions)."""
    res = {}
    pool = pool_prepare(d["t_pool"], d["pool_reads"], ring)
    cbU = jeffreys(pool["D"].sum(0), pool["L"].sum(0))  # session U, other templates

    log("batch_cdp: data, bootstrap, null")
    prep = batch_prepare(d["t50"], d["reads"], d["u_read"], ring)
    point = batch_stats(prep, cbU)
    boot = TemplateBootstrap(np.arange(BATCH_TEMPLATES), n_boot, rng)
    reps = [batch_stats(prep, cbU, w) for w in boot.W]
    sums_all = prep["sums_x"]
    cb_b = jeffreys(sums_all["S1"].sum(0), sums_all["L"].sum(0), prep["n"])
    nulls = []
    for _ in range(n_null):
        sim = simulate_reads(d["t50"], cb_b, prep["n"], rng).transpose(1, 0, 2, 3)
        u_sim = simulate_reads(d["t50"], cbU, 1, rng)[0]
        cbU_sim = jeffreys(simulate_counts(pool["L"], cbU, rng).sum(0), pool["L"].sum(0))
        nulls.append(batch_stats(batch_prepare(d["t50"], sim, u_sim, ring), cbU_sim))
    res["batch"] = with_intervals(point, reps, nulls)
    by_class = np.array([r["rho_by_class"] for r in reps])
    res["batch"]["rho_by_class_ci"] = [interval(by_class[:, c]) for c in range(by_class.shape[1])]
    res["batch"]["n_templates"], res["batch"]["n_reads"] = len(d["t50"]), prep["n"]

    log("unique pool: data, bootstrap, null")
    point = pool_stats(pool)
    boot_u = TemplateBootstrap(np.arange(len(d["t_pool"])), n_boot, rng)
    reps = [pool_stats(pool, w) for w in boot_u.W]
    nulls = []
    for _ in range(n_null):
        sim = simulate_reads(d["t_pool"], cbU, 1, rng)[0]
        nulls.append(pool_stats(pool_prepare(d["t_pool"], sim, ring)))
    res["unique_pool"] = with_intervals(point, reps, nulls)
    res["unique_pool"]["n_templates"] = len(d["t_pool"])
    res["unique_pool"]["map_profiles"] = map_summary(map_stats(pool["M"], pool["folds"], ring=ring))
    halves = np.arange(len(d["t50"])) % 2
    res["batch"]["map_profiles"] = map_summary(map_stats(prep["M"], halves, ring=ring))
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scantrust noise statistics without the frame")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "noise_sources_no_frame.yaml"
    )
    args = parser.parse_args(argv)
    text = args.config.read_text()
    cfg = yaml.safe_load(text)
    start = time.time()

    def log(msg):
        print(f"[{time.time() - start:6.0f} s] {msg}", flush=True)

    log("reading the originals")
    images = scantrust_images(ROOT / cfg["data_dir"], cfg["scantrust"])
    pattern = without_frame(images)
    log("point values with the frame (check against noise_sources)")
    with_frame = point_values(images, cfg["map_ring_with_frame"])
    del images
    rng = np.random.default_rng(cfg["seed"])
    scantrust = run(pattern, cfg["n_null"], cfg["n_boot"], cfg["map_ring"], rng, log)

    result = {
        "experiment": "noise_sources_no_frame",
        "data": "originals and templates only",
        "git": git_state(),
        "config": cfg,
        "symbols": "pattern only: distance >= 2 from the edge (48 x 48)",
        "scantrust": scantrust,
        "with_frame_point": with_frame,
        "seconds": round(time.time() - start),
    }
    out = (
        ROOT
        / "results"
        / f"noise_sources_no_frame_{hashlib.sha1(text.encode()).hexdigest()[:8]}.json"
    )
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(_round(result, 5), indent=1))
    for key in ("batch", "unique_pool"):
        r = scantrust[key]["image_sd_image_over_binomial"]
        before = with_frame[key]["image_sd_image_over_binomial"]
        print(
            f"{key}: image / binomial {r['value']:.3f} {np.round(r['ci'], 3).tolist()} "
            f"without the frame, {before:.3f} with it"
        )
    print(f"written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
