"""Synthetic generators for the F/I/O identifiability story (appendix A factor model).
Reused by static (matplotlib) and later interactive (plotly) figures.
"""
import numpy as np

def make_subspaces(d=12, r_F=3, r_I=3, r_O=3, seed=0):
    """Orthonormal block loadings U_F, U_I, U_O spanning disjoint subspaces of R^d."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    U_F = Q[:, :r_F]
    U_I = Q[:, r_F:r_F+r_I]
    U_O = Q[:, r_F+r_I:r_F+r_I+r_O]
    return U_F, U_I, U_O

def sample_events(n=400, r_F=3, r_I=3, r_O=3, seed=1,
                  p=(0.45, 0.35, 0.20), noise=0.05):
    """Latent samples per event class.
    agreement : divergent latents aligned across agents (small delta off F)
    disagreement: divergent latents diverge (large delta on I+O)
    resolution: O-latent moves toward partner's I (arrow toward I_B)
    Returns dict with latent arrays + event labels.
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(["agree","disagree","resolve"], size=n, p=p)
    f   = rng.standard_normal((n, r_F))            # shared frame latent
    a   = rng.standard_normal((n, r_I))            # A self-intention
    b   = rng.standard_normal((n, r_O))            # B self-intention (target of O)
    bhat= np.empty_like(b)                          # A's model of B
    for i, e in enumerate(labels):
        if e == "agree":
            bhat[i] = b[i] + noise*rng.standard_normal(r_O)        # aligned
        elif e == "disagree":
            bhat[i] = -b[i] + 0.6*rng.standard_normal(r_O)         # divergent
        else: # resolve: partway from divergent toward b (the O->I_B motion)
            bhat[i] = 0.15*(-b[i]) + 0.85*b[i] + noise*rng.standard_normal(r_O)
    return dict(labels=labels, f=f, a=a, b=b, bhat=bhat)

def embed(ev, U_F, U_I, U_O, noise=0.04, seed=2):
    """Map latents into R^d activations for agent A and agent B."""
    rng = np.random.default_rng(seed)
    d = U_F.shape[0]; n = ev["f"].shape[0]
    xA = ev["f"]@U_F.T + ev["a"]@U_I.T + ev["bhat"]@U_O.T + noise*rng.standard_normal((n,d))
    xB = ev["f"]@U_F.T + ev["b"]@U_I.T + (ev["a"])@U_O.T + noise*rng.standard_normal((n,d))
    return xA, xB

def procrustes(xA, xB):
    """Orthogonal Procrustes R minimizing ||R xA - xB||; return R and residual."""
    M = xB.T @ xA
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    resid = (R @ xA.T).T - xB
    return R, resid

def canonical_correlations(XA, XB, k=None):
    """Canonical correlations between column spaces of XA, XB (already centered)."""
    Qa,_ = np.linalg.qr(XA - XA.mean(0))
    Qb,_ = np.linalg.qr(XB - XB.mean(0))
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    s = np.clip(s, 0, 1)
    return s if k is None else s[:k]

def sawtooth_pr(T=120, seed=3, decay=0.93, n_disagree=4, jump=2.4, floor=1.2):
    """Residual participation ratio over interaction time: contraction + disagreement spikes."""
    rng = np.random.default_rng(seed)
    pr = np.empty(T); val = 6.0
    spikes = np.sort(rng.choice(np.arange(12, T-6), size=n_disagree, replace=False))
    spike_set = set(spikes.tolist())
    for t in range(T):
        if t in spike_set:
            val += jump                      # disagreement re-injects variance
        val = floor + (val-floor)*decay      # grounded contraction toward floor
        pr[t] = val + 0.04*rng.standard_normal()
    return pr, spikes
