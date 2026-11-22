"""
Two-way (episode x cell-at-turn) centering, for partialling out a nuisance factor's
turn-conditional mean before frame estimation.

grounding_estimator.center_by_scenario removes each episode's own across-turn mean
(isolating within-episode variation from cross-episode content variance). It does NOT
remove a systematic (turn, cell) interaction -- e.g. if a designed factor's turns 2-3 have
a different characteristic shape than another cell's, that shape difference survives
per-episode centering (it's not a level shift, it's a per-turn deviation-from-own-mean that
itself differs by cell) and still dilutes pooled PCA/Procrustes across cells.

center_by_cell_at_turn additionally removes each (turn, cell)'s across-episode mean. This
is legitimate ONLY for a cell factor that's orthogonal to (uncorrelated with) whatever
outcome variable a downstream test depends on -- e.g. mirror_task_generator_v2's `confident`
factor, designed as pure wording noise independent of true `resolved` status. Partialling
out a factor that IS the outcome variable (e.g. `resolved` itself, which determines the
agree/disagree branch H2's differentiation test measures) is circular: it would manufacture
apparent invariance-to-outcome by construction rather than discover it. The theoretically
grounded way to condition F-estimation on outcome is subspace_id.py's
initialize_F_from_agreement (restrict to the model's own exogenous "agree" label), not a
blanket removal of a ground-truth-encoding design variable.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np


def _is_same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True if a and b induce the same equivalence classes over the rows (a bijective mapping
    between their value sets) -- i.e. b is recoverable from a alone (and vice versa), the
    signature of passing the outcome variable itself (or a relabeled copy of it) as cell_labels.
    """
    a_to_b, b_to_a = {}, {}
    for av, bv in zip(a.tolist(), b.tolist()):
        if a_to_b.setdefault(av, bv) != bv:
            return False
        if b_to_a.setdefault(bv, av) != av:
            return False
    return True


def center_by_cell_at_turn(
    X: np.ndarray, turn_idx: List[int], cell_labels: List, outcome_labels: Optional[List] = None,
) -> np.ndarray:
    """Remove each (turn, cell)'s across-episode mean. Apply AFTER center_by_scenario.

    cell_labels: per-row label constant within an episode (e.g. a (mechanism, confident)
    tuple). Rows sharing (turn_idx, cell_labels) have their group mean subtracted.

    outcome_labels: optional per-row outcome variable a downstream test depends on (e.g.
    `resolved`). If given, this raises rather than silently manufacturing circular invariance
    when cell_labels induces the same partition as outcome_labels -- see module docstring.
    Omit only when you have independently confirmed cell_labels is orthogonal to the outcome.
    """
    if outcome_labels is not None:
        cell_arr_check = np.asarray(cell_labels, dtype=object)
        outcome_arr_check = np.asarray(outcome_labels, dtype=object)
        if _is_same_partition(cell_arr_check, outcome_arr_check):
            raise ValueError(
                "cell_labels induces the same partition as outcome_labels -- partialling this "
                "out would manufacture apparent invariance-to-outcome by construction rather "
                "than discover it (see module docstring). Pass a cell factor that is "
                "independently known to be orthogonal to the outcome, e.g. mirror_task_generator_v2's "
                "`confident` wording factor, not `resolved` itself or anything equivalent to it."
            )

    X_out = X.copy()
    turn_idx = np.asarray(turn_idx)
    cell_arr = np.asarray(cell_labels, dtype=object)
    for t in np.unique(turn_idx):
        for c in np.unique(cell_arr):
            mask = (turn_idx == t) & (cell_arr == c)
            if mask.sum() < 2:
                continue
            X_out[mask] = X_out[mask] - X_out[mask].mean(axis=0, keepdims=True)
    return X_out
