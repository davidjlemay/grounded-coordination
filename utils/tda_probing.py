"""
Persistent homology on LLM activation clouds with grounding-event-conditioned filtrations.

Uses gudhi.RipsComplex directly (avoids tensorflow dependency in VR_trajectories.py).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import gudhi as gd
    GUDHI_AVAILABLE = True
except ImportError:
    GUDHI_AVAILABLE = False
    gd = None  # type: ignore


def _require_gudhi():
    if not GUDHI_AVAILABLE:
        raise ImportError("gudhi is required for TDA probing. Install with: pip install gudhi")


# ---------------------------------------------------------------------------
# Core PH computation
# ---------------------------------------------------------------------------

def compute_ph(
    X: np.ndarray,
    max_dim: int = 2,
    max_edge: Optional[float] = None,
) -> "gd.SimplexTree":
    """Compute persistent homology of a point cloud using Rips complex.

    X: [n_points, d] point cloud (should be PCA-projected first for LLM activations).
    max_edge: filtration radius cutoff. Defaults to 2 × median pairwise distance.
    Returns a gudhi SimplexTree with persistence computed.
    """
    _require_gudhi()
    if max_edge is None:
        # Compute on a subsample for speed if large
        n = min(len(X), 200)
        idx = np.random.default_rng(0).choice(len(X), n, replace=False)
        dists = np.linalg.norm(X[idx][:, None] - X[idx][None, :], axis=-1)
        max_edge = float(2 * np.median(dists[dists > 0]))

    rc = gd.RipsComplex(points=X.astype(np.float64), max_edge_length=max_edge)
    st = rc.create_simplex_tree(max_dimension=max_dim)
    st.persistence()
    return st


def event_filtered_persistence(
    X: np.ndarray,
    event_labels: List[str],
    event_type: str,
    max_dim: int = 2,
    max_edge: Optional[float] = None,
) -> Optional["gd.SimplexTree"]:
    """Compute PH on the subset of X matching event_type.

    Implements the grounding-event-conditioned filtration from §4 of the proposal:
    agreement steps identify F-directions; disagreement identifies I⊕O.

    Returns None if fewer than 4 matching points (too few for meaningful PH).
    """
    _require_gudhi()
    mask = np.array(event_labels) == event_type
    if mask.sum() < 4:
        return None
    return compute_ph(X[mask], max_dim=max_dim, max_edge=max_edge)


# ---------------------------------------------------------------------------
# Diagram comparison
# ---------------------------------------------------------------------------

def get_persistence_diagrams(st: "gd.SimplexTree", max_dim: int = 2) -> Dict[int, np.ndarray]:
    """Extract persistence diagrams per homology dimension from a SimplexTree.

    Returns {dim: ndarray [n_pairs, 2]} where each row is (birth, death).
    Infinite bars (death=inf) are excluded.
    """
    _require_gudhi()
    diagrams: Dict[int, list] = {d: [] for d in range(max_dim + 1)}
    for dim, (birth, death) in st.persistence():
        if death != float("inf") and dim <= max_dim:
            diagrams[dim].append((birth, death))
    return {d: np.array(v) if v else np.empty((0, 2)) for d, v in diagrams.items()}


def compare_persistence_diagrams(
    diag_A: "gd.SimplexTree",
    diag_B: "gd.SimplexTree",
    max_dim: int = 2,
) -> Dict[str, float]:
    """Compute bottleneck distance between persistence diagrams (per dimension).

    Returns {'H0': float, 'H1': float, 'H2': float}.
    NaN if a dimension has no finite bars in one of the diagrams.
    """
    _require_gudhi()
    result: Dict[str, float] = {}
    diagrams_A = get_persistence_diagrams(diag_A, max_dim)
    diagrams_B = get_persistence_diagrams(diag_B, max_dim)

    for dim in range(max_dim + 1):
        dA = diagrams_A[dim]
        dB = diagrams_B[dim]
        if len(dA) == 0 or len(dB) == 0:
            result[f"H{dim}"] = float("nan")
            continue
        dist = gd.bottleneck_distance(dA.tolist(), dB.tolist())
        result[f"H{dim}"] = float(dist)
    return result


# ---------------------------------------------------------------------------
# Sawtooth detection (H2 verification)
# ---------------------------------------------------------------------------

def detect_sawtooth(
    pr_trajectory: List[float],
    event_labels: List[str],
    window: int = 3,
) -> Dict:
    """Check whether PR trajectory shows sawtooth aligned with disagree events.

    For each disagree event at time t, tests whether pr_trajectory[t] is a local
    maximum relative to the surrounding `window` steps on each side.

    Returns:
        spike_times: list of disagree-event timesteps
        pr_at_spikes: PR values at those timesteps
        contraction_rate: mean PR slope between spikes (should be negative = contraction)
        sawtooth_score: fraction of disagree events that are local PR maxima
    """
    pr = np.array(pr_trajectory)
    labels = np.array(event_labels)
    T = min(len(pr), len(labels))
    pr, labels = pr[:T], labels[:T]

    disagree_times = np.where(labels == "disagree")[0].tolist()

    if not disagree_times:
        return dict(
            spike_times=[],
            pr_at_spikes=[],
            contraction_rate=float("nan"),
            sawtooth_score=0.0,
        )

    is_local_max = []
    for t in disagree_times:
        lo = max(0, t - window)
        hi = min(T, t + window + 1)
        neighborhood = pr[lo:hi]
        is_local_max.append(bool(pr[t] >= neighborhood.max() - 1e-9))

    sawtooth_score = float(np.mean(is_local_max))

    # Contraction rate: mean PR slope between consecutive disagree events
    if len(disagree_times) >= 2:
        slopes = []
        for i in range(len(disagree_times) - 1):
            t0, t1 = disagree_times[i], disagree_times[i + 1]
            if t1 > t0 + 1:
                slopes.append((pr[t1] - pr[t0]) / (t1 - t0))
        contraction_rate = float(np.mean(slopes)) if slopes else float("nan")
    else:
        contraction_rate = float("nan")

    return dict(
        spike_times=disagree_times,
        pr_at_spikes=[float(pr[t]) for t in disagree_times],
        contraction_rate=contraction_rate,
        sawtooth_score=sawtooth_score,
    )
