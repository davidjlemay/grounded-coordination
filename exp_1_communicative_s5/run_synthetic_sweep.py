"""WP-E (E2): synthetic noise x sample-size sweep for frame identifiability (corrected Thm 1).

Empirical companion to App. A's Theorem 1 under ordinary independent additive isotropic
Gaussian noise. Everything is the centered configuration (center_by_scenario, PCA 0.95), run
through the same estimator calls validate_synthetic.py uses.

Three data families:

  generator      synthetic_generator.generate() as-is. sigma_eps2 x n_episodes x seeds grid.
                 Records largest principal angle F_hat vs true Q_F (deg), frame_dim - true r_F,
                 k, PR z under the row null and under the turn-matched null.
  noframe_turn   NO shared frame latent: A and B carry independent latents, plus the SAME
                 turn-dependent mean shift m(t) (and independent noise). sigma grid, n=2000.
                 Expected: row-null z high (false positive), turn-null z ~ 0.
  episode_frame  Positive control for the turn null: generate() with the population turn offset
                 g(t) switched off (frame_pop_amplitude=0), plus a frame latent h_{i,t} drawn
                 iid per (episode, turn) and shared by A and B along Q_F. No shared turn mean.
                 sigma grid, n=2000. Expected: both nulls give high z.

Note on the generator family: after per-episode centering, the generator's ONLY surviving frame
component is g(t) - mean_t g(t), which is identical across episodes -- i.e. a shared per-turn
mean. A turn-matched null preserves it, so z_turn ~ 0 there is expected and is a property of the
generator, not of the estimator. The episode_frame family is the one that tests the turn null's
power.

z convention matches the paper: z = (null_mean - PR) / null_std.

Usage:
    python -m exp_1_communicative_s5.run_synthetic_sweep --out_dir results/rebuttal/wp_e \
        --n_perms 200 --n_seeds 5 --workers 2
"""
from __future__ import annotations

import os

# Keep each worker's BLAS small: we parallelize over cells instead.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "3")

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gen import procrustes  # noqa: E402
from utils.grounding_estimator import (  # noqa: E402
    center_by_scenario,
    grounding_metrics_from_activations,
    participation_ratio,
    pca_filter,
)
from utils.subspace_id import em_bootstrap  # noqa: E402

from exp_1_communicative_s5.synthetic_generator import SyntheticSpec, generate  # noqa: E402
from exp_1_communicative_s5.validate_synthetic import _principal_angle  # noqa: E402

try:
    from utils.null_controls import episode_permutation, pr_null  # type: ignore  # noqa: E402
    NULL_CONTROLS_SOURCE = "utils.null_controls"
except ImportError:
    # --- _compat: delete at merge, use utils.null_controls ---
    NULL_CONTROLS_SOURCE = "_compat"

    def episode_permutation(scenario_ids: np.ndarray, turn_idx: np.ndarray, rng: np.random.Generator,
                            strata: np.ndarray | None = None,
                            require_differ: np.ndarray | None = None,
                            ) -> tuple[np.ndarray, int]:
        """Row index array that re-pairs whole episodes, keeping each row's turn fixed.
        Returns (perm, n_unpaired)."""
        sids = np.asarray(scenario_ids)
        turns = np.asarray(turn_idx)
        n = len(sids)
        eps, first = np.unique(sids, return_index=True)
        ep_of_row = np.searchsorted(eps, sids)
        n_ep = len(eps)
        row_of = {(int(e), int(t)): r for r, (e, t) in enumerate(zip(ep_of_row, turns))}
        ep_stratum = None if strata is None else np.asarray(strata)[first]
        ep_label = None if require_differ is None else np.asarray(require_differ)[first]

        partner = np.arange(n_ep)
        n_unpaired_ep = 0
        if ep_stratum is None and ep_label is None:
            # Uniform derangement of episodes (j != i), by rejection.
            if n_ep > 1:
                while True:
                    p = rng.permutation(n_ep)
                    if not np.any(p == np.arange(n_ep)):
                        partner = p
                        break
        else:
            groups = np.zeros(n_ep, dtype=int) if ep_stratum is None else np.unique(ep_stratum, return_inverse=True)[1]
            for g in np.unique(groups):
                members = np.flatnonzero(groups == g)
                for i in members:
                    elig = members[members != i]
                    if ep_label is not None:
                        elig = elig[ep_label[elig] != ep_label[i]]
                    if len(elig) == 0:
                        n_unpaired_ep += 1
                        continue
                    partner[i] = rng.choice(elig)

        perm = np.arange(n)
        n_unpaired_rows = 0
        for r in range(n):
            j = row_of.get((int(partner[ep_of_row[r]]), int(turns[r])))
            if j is None:
                n_unpaired_rows += 1
            else:
                perm[r] = j
        return perm, int(n_unpaired_ep + n_unpaired_rows)

    def pr_null(xA_p: np.ndarray, xB_p: np.ndarray, perm_fn, n_perms: int, seed: int) -> tuple[float, float]:
        """PR null mean/std; perm_fn(rng) -> perm. With perm_fn = row shuffle it must equal
        grounding_estimator.random_rotation_null exactly for the same seed."""
        rng = np.random.default_rng(seed)
        n = xA_p.shape[0]
        prs = []
        for _ in range(n_perms):
            perm = perm_fn(rng)
            _, delta = procrustes(xA_p[perm], xB_p)
            Sigma = delta.T @ delta / n
            prs.append(participation_ratio(Sigma))
        return float(np.mean(prs)), float(np.std(prs))
    # --- end _compat ---


SIGMAS = [0.003, 0.01, 0.03, 0.1, 0.3]
NS = [500, 2000, 8000]
N_TURNS = 4


# ---------------------------------------------------------------------------
# Data families
# ---------------------------------------------------------------------------

def _rows_meta(n_episodes: int) -> Tuple[List[str], np.ndarray, List[str]]:
    sids = [f"synth_{i:06d}" for i in range(n_episodes) for _ in range(N_TURNS)]
    turns = np.tile(np.arange(N_TURNS), n_episodes)
    return sids, turns, ["null", "disagree", "resolve", "agree"] * n_episodes


def make_generator(sigma: float, n: int, seed: int):
    ds = generate(SyntheticSpec(sigma_eps2=sigma, n_episodes=n, seed=seed))
    turns = np.array([e["turn_idx"] for e in ds.events_log])
    labels = [e["event_type"] for e in ds.events_log]
    return ds.xA, ds.xB, list(ds.scenario_ids), turns, labels, ds.Q[:, :ds.spec.r_F], ds.spec.r_F


def make_episode_frame(sigma: float, n: int, seed: int, frame_var: float = 1.0):
    """generate() with g(t) off, plus a shared per-(episode, turn) frame latent along Q_F."""
    spec = SyntheticSpec(sigma_eps2=sigma, n_episodes=n, seed=seed, frame_pop_amplitude=0.0)
    ds = generate(spec)
    rng = np.random.default_rng(10_000 + seed)
    Q_F = ds.Q[:, :spec.r_F]
    h = rng.standard_normal((ds.xA.shape[0], spec.r_F)) * np.sqrt(frame_var)
    shared = h @ Q_F.T
    turns = np.array([e["turn_idx"] for e in ds.events_log])
    labels = [e["event_type"] for e in ds.events_log]
    return ds.xA + shared, ds.xB + shared, list(ds.scenario_ids), turns, labels, Q_F, spec.r_F


def make_noframe_turnmeans(sigma: float, n: int, seed: int, d: int = 14, r_lat: int = 2,
                           r_turn: int = 3, turn_amp: float = 1.0, noise_dim_var: float = 0.003,
                           overlap: bool = False):
    """No shared frame: A and B carry INDEPENDENT r_lat-dim latents (unit var), plus the SAME
    turn mean m(t) in an r_turn-dim subspace, plus junk dims and isotropic per-agent noise sigma
    -- same ambient d and noise model as the generator.

    overlap=False (default, 'noframe_turn'): latents live in a subspace disjoint from the turn
    subspace, so a mismatched turn adds residual variance in NEW directions -> the row null's PR
    rises -> spurious positive z.
    overlap=True ('noframe_turn_overlap'): r_lat=4 latents span the turn subspace too, so a
    mismatched turn mean concentrates residual variance in directions already present -> the row
    null's PR FALLS -> spurious negative z. Either way the row-null z is driven by turn structure."""
    rng = np.random.default_rng(20_000 + seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Q_turn = Q[:, :r_turn]
    if overlap:
        Q_lat = Q[:, :r_lat]
        used = max(r_lat, r_turn)
    else:
        Q_lat = Q[:, r_turn:r_turn + r_lat]
        used = r_turn + r_lat
    Q_junk = Q[:, used:]
    m = rng.standard_normal((N_TURNS, r_turn)) * turn_amp @ Q_turn.T  # [4, d]
    n_rows = n * N_TURNS
    sids, turns, labels = _rows_meta(n)

    def agent():
        lat = rng.standard_normal((n_rows, r_lat)) @ Q_lat.T
        junk = rng.standard_normal((n_rows, Q_junk.shape[1])) * np.sqrt(noise_dim_var) @ Q_junk.T
        eps = rng.standard_normal((n_rows, d)) * np.sqrt(sigma)
        return m[turns] + lat + junk + eps

    xA, xB = agent(), agent()
    return xA, xB, sids, turns, labels, None, 0


def make_noframe_turnmeans_overlap(sigma: float, n: int, seed: int):
    return make_noframe_turnmeans(sigma, n, seed, r_lat=4, overlap=True)


FAMILIES: Dict[str, Callable] = {
    "generator": make_generator,
    "episode_frame": make_episode_frame,
    "noframe_turn": make_noframe_turnmeans,
    "noframe_turn_overlap": make_noframe_turnmeans_overlap,
}


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------

def _f_hat_angle_deg(xA_c, xB_c, labels, Q_F: np.ndarray, r_F: int) -> Tuple[float, int]:
    """validate_synthetic's procedure: em_bootstrap with true r_F, then largest principal angle
    between F_hat and true Q_F projected through xB_c's PCA basis."""
    boot = em_bootstrap(xA_c, xB_c, labels, r_F=r_F)
    k = boot["k"]
    Xc = xB_c - xB_c.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    W = Vt[:k].T
    ang = _principal_angle(boot["F_hat"], W.T @ Q_F)
    return float(np.degrees(ang)), int(k)


def run_cell(task: Dict) -> Dict:
    t0 = time.time()
    fam, sigma, n, seed, n_perms, n_boot = (task[k] for k in ("family", "sigma_eps2", "n_episodes",
                                                                "seed", "n_perms", "n_boot"))
    xA, xB, sids, turns, labels, Q_F, r_F_true = FAMILIES[fam](sigma, n, seed)
    xA_c = center_by_scenario(xA, sids)
    xB_c = center_by_scenario(xB, sids)

    # Row null, frame_dim, k: exactly the evaluate.py/validate_synthetic call.
    m = grounding_metrics_from_activations(xA_c, xB_c, labels, null_perms=n_perms, null_seed=seed,
                                           scenario_ids=sids, n_boot=n_boot)
    k = m["k"]
    xA_p = pca_filter(xA_c)[0][:, :k]
    xB_p = pca_filter(xB_c)[0][:, :k]
    sids_arr = np.asarray(sids)
    turn_mean, turn_std = pr_null(
        xA_p, xB_p, lambda rng: episode_permutation(sids_arr, turns, rng)[0], n_perms, seed)

    out = dict(family=fam, sigma_eps2=sigma, n_episodes=n, seed=seed, k=k,
               PR=m["PR"], frame_dim=m["frame_dim"],
               frame_dim_significant=m["frame_dim_significant"], frame_dim_elbow=m["frame_dim_elbow"],
               row_null_mean=m["null_mean"], row_null_std=m["null_std"],
               z_row=(m["null_mean"] - m["PR"]) / m["null_std"],
               turn_null_mean=turn_mean, turn_null_std=turn_std,
               z_turn=(turn_mean - m["PR"]) / turn_std if turn_std > 0 else float("nan"))
    if Q_F is not None:
        ang, k_em = _f_hat_angle_deg(xA_c, xB_c, labels, Q_F, r_F_true)
        out.update(angle_deg=ang, k_em=k_em, r_F_true=r_F_true, r_F_bias=m["frame_dim"] - r_F_true)
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Summary + plot
# ---------------------------------------------------------------------------

def _median_table(cells: List[Dict], family: str, keys: List[str]) -> List[Dict]:
    rows = []
    sub = [c for c in cells if c["family"] == family]
    for n in sorted({c["n_episodes"] for c in sub}):
        for s in sorted({c["sigma_eps2"] for c in sub}):
            g = [c for c in sub if c["n_episodes"] == n and c["sigma_eps2"] == s]
            if not g:
                continue
            row = dict(n_episodes=n, sigma_eps2=s, n_seeds=len(g))
            for key in keys:
                vals = np.array([c[key] for c in g], dtype=float)
                row[key + "_median"] = float(np.median(vals))
                row[key + "_min"] = float(vals.min())
                row[key + "_max"] = float(vals.max())
            rows.append(row)
    return rows


def plot(summary: Dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e6e5e1"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    def style(ax, title, ylabel):
        ax.set_xscale("log")
        ax.set_xlabel(r"noise variance $\sigma_\varepsilon^2$", color=ink2)
        ax.set_ylabel(ylabel, color=ink2)
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.grid(True, color=grid, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(ink2)
        ax.tick_params(colors=ink2)

    gen = summary["generator"]
    for ax, key, title, ylabel in [
        (axes[0], "angle_deg", r"(a) Largest angle $\hat F$ vs true $Q_F$", "degrees"),
        (axes[1], "r_F_bias", r"(b) Frame-dim bias $\hat r_F - r_F$", "components"),
    ]:
        for c, n in zip(colors, sorted({r["n_episodes"] for r in gen})):
            rs = [r for r in gen if r["n_episodes"] == n]
            x = np.array([r["sigma_eps2"] for r in rs])
            y = np.array([r[key + "_median"] for r in rs])
            lo = y - np.array([r[key + "_min"] for r in rs])
            hi = np.array([r[key + "_max"] for r in rs]) - y
            ax.errorbar(x, y, yerr=[lo, hi], color=c, lw=2, marker="o", ms=6, capsize=3,
                        label=f"n = {n} episodes")
        style(ax, title, ylabel)
    axes[1].axhline(0, color=ink2, lw=1, ls="--")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=ink2)

    ax = axes[2]
    for fam, ls, mk, tag in [("noframe_turn", "-", "o", "disjoint"), ("noframe_turn_overlap", ":", "s", "overlap")]:
        nf = summary.get(fam) or []
        if not nf:
            continue
        x = np.array([r["sigma_eps2"] for r in nf])
        for c, key, lab in [(colors[0], "z_row", "row null"), (colors[1], "z_turn", "turn-matched null")]:
            y = np.array([r[key + "_median"] for r in nf])
            lo = y - np.array([r[key + "_min"] for r in nf])
            hi = np.array([r[key + "_max"] for r in nf]) - y
            ax.errorbar(x, y, yerr=[lo, hi], color=c, lw=2, ls=ls, marker=mk, ms=6, capsize=3,
                        label=f"{lab} ({tag})")
    ax.axhline(-2, color=ink2, lw=1, ls="--")
    ax.axhline(2, color=ink2, lw=1, ls="--")
    ax.text(SIGMAS[0], 2, " z = \u00b12", va="bottom", color=ink2, fontsize=8)
    style(ax, "(c) No frame, shared turn means (n = 2000)", r"PR $z$ = (null mean $-$ PR)/SD")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=ink2)

    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=str(_ROOT / "results" / "rebuttal" / "wp_e"))
    ap.add_argument("--n_perms", type=int, default=200)
    ap.add_argument("--n_boot", type=int, default=2, help="bootstrap reps inside grounding_metrics (unused here)")
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="first seed; seeds are seed..seed+n_seeds-1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--variant_n", type=int, default=2000)
    ap.add_argument("--families", default="generator,noframe_turn,noframe_turn_overlap,episode_frame",
                    help="comma-separated families to run")
    ap.add_argument("--reuse_json", default=None,
                    help="existing synthetic_sweep.json; its cells for families NOT being run are kept")
    ap.add_argument("--only_cell", action="store_true", help="time one n=8000 generator cell and exit")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = dict(n_perms=args.n_perms, n_boot=args.n_boot)
    seeds = list(range(args.seed, args.seed + args.n_seeds))
    if args.only_cell:
        for n in NS:
            r = run_cell(dict(family="generator", sigma_eps2=0.01, n_episodes=n, seed=0, **base))
            print(json.dumps(r))
        return

    fams = args.families.split(",")
    tasks = []
    if "generator" in fams:
        tasks += [dict(family="generator", sigma_eps2=s, n_episodes=n, seed=sd, **base)
                  for n in NS for s in SIGMAS for sd in seeds]
    tasks += [dict(family=f, sigma_eps2=s, n_episodes=args.variant_n, seed=sd, **base)
              for f in fams if f != "generator" for s in SIGMAS for sd in seeds]
    # Largest cells first for better load balance.
    tasks.sort(key=lambda t: -t["n_episodes"])

    t0 = time.time()
    cells = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_cell, tasks), 1):
            cells.append(r)
            print(f"[{i}/{len(tasks)}] {r['family']} n={r['n_episodes']} s2={r['sigma_eps2']} "
                  f"seed={r['seed']} z_row={r['z_row']:.2f} z_turn={r['z_turn']:.2f} "
                  f"angle={r.get('angle_deg', float('nan')):.1f} fd={r['frame_dim']} ({r['seconds']:.0f}s)",
                  flush=True)
    wall = time.time() - t0
    reused = []
    if args.reuse_json:
        prev = json.loads(Path(args.reuse_json).read_text())
        reused = [c for c in prev["cells"] if c["family"] not in fams]
        wall += prev["meta"].get("wall_clock_s", 0.0)
        cells += reused

    keys_gen = ["angle_deg", "r_F_bias", "frame_dim", "z_row", "z_turn", "k", "PR", "row_null_mean",
                "turn_null_mean"]
    keys_nf = ["z_row", "z_turn", "frame_dim", "k", "PR", "row_null_mean", "turn_null_mean"]
    summary = {
        "generator": _median_table(cells, "generator", keys_gen),
        "episode_frame": _median_table(cells, "episode_frame", keys_gen),
        "noframe_turn": _median_table(cells, "noframe_turn", keys_nf),
        "noframe_turn_overlap": _median_table(cells, "noframe_turn_overlap", keys_nf),
    }
    result = dict(
        cells=sorted(cells, key=lambda c: (c["family"], c["n_episodes"], c["sigma_eps2"], c["seed"])),
        summary=summary,
        meta=dict(git_sha=_git_sha(), args=vars(args), wall_clock_s=wall, n_cells=len(cells),
                  seeds=seeds, sigmas=SIGMAS, ns=NS, configuration="centered, PCA 0.95",
                  null_controls_source=NULL_CONTROLS_SOURCE,
                  n_reused_cells=len(reused), families_run=fams,
                  z_convention="(null_mean - PR) / null_std",
                  angle="largest principal angle, F_hat (em_bootstrap, true r_F) vs W.T @ Q_F",
                  r_F_bias="frame_dim (min(significant, elbow)) - true r_F"),
    )
    (out_dir / "synthetic_sweep.json").write_text(json.dumps(result, indent=1))
    plot(summary, out_dir / "synthetic_sweep.png")
    print(f"wrote {out_dir}/synthetic_sweep.json and .png in {wall:.0f}s")


if __name__ == "__main__":
    main()
