"""Population/ensemble form of the Appendix A.5 soft-update grounding operator.

A.5 defines G_{u,sigma^2}(Sigma) = Sigma - Sigma u (u^T Sigma u + sigma^2)^-1 u^T Sigma as a
contraction on ONE interacting pair's posterior covariance over a divergent latent. The
estimator this repo actually runs (utils/pr_trajectory.py) can't observe that per-pair
posterior directly -- there's one activation sample per (episode, turn), not repeated draws
from the same pair -- so it measures Cov_episode[delta_t], the covariance ACROSS episodes of
the residual at a fixed turn, instead.

Those are the same object under one explicit assumption: population-homogeneous grounding --
every episode receives the same operator (same direction u, same informativeness sigma^2) at
the same turn, which holds here because the testbed schedule is fully scripted and content-
independent (mirror_task_generator.py: every episode runs null -> disagree -> resolve ->
{agree|disagree}). Under that assumption G is linear in Sigma, so applying the same G to every
episode's own (unobserved) divergent-latent value commutes with taking the covariance across
episodes: Cov_episode[G-updated z] = G(Cov_episode[z]). The cross-episode covariance obeys the
identical recursive contraction law as a single pair's posterior, which is what licenses
exp_1_communicative_s5/synthetic_generator.py's per-episode Kalman sampling as a way to produce
data with a KNOWN Cov_episode[delta_t] trajectory to validate the (turn-pooled) estimator
against.
"""
from __future__ import annotations

import numpy as np


def soft_update(Sigma: np.ndarray, u: np.ndarray, sigma2: float) -> np.ndarray:
    """A.5's G_{u,sigma^2}(Sigma) = Sigma - Sigma u (u^T Sigma u + sigma^2)^-1 u^T Sigma.

    u need not be unit norm (normalized internally). sigma2 -> 0 recovers the hard projection
    (A.5(iii)); sigma2 -> inf leaves Sigma unchanged (uninformative grounding).
    """
    u = np.asarray(u, dtype=float)
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        return Sigma.copy()
    u = u / norm
    Su = Sigma @ u
    denom = float(u @ Su) + sigma2
    if denom <= 1e-12:
        return Sigma.copy()
    return Sigma - np.outer(Su, Su) / denom


def kalman_gain(Sigma: np.ndarray, u: np.ndarray, sigma2: float) -> np.ndarray:
    """The gain vector K = Sigma u / (u^T Sigma u + sigma^2) used by both soft_update (on
    covariances) and kalman_measurement_update (on samples) -- kept as one function so the two
    stay numerically consistent."""
    u = np.asarray(u, dtype=float)
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        return np.zeros_like(u)
    u = u / norm
    Su = Sigma @ u
    denom = float(u @ Su) + sigma2
    if denom <= 1e-12:
        return np.zeros_like(u)
    return Su / denom


def kalman_measurement_update(
    e: np.ndarray, Sigma: np.ndarray, u: np.ndarray, sigma2: float, rng: np.random.Generator
) -> tuple:
    """Sample-level counterpart to soft_update: a noisy scalar measurement of u.e (true value 0,
    i.e. grounded/resolved), observation noise variance sigma2. Because this is the standard
    Kalman scalar-measurement update on a Gaussian prior, Cov[e_new] = soft_update(Sigma, u,
    sigma2) exactly (not just in expectation) -- so a generator built from repeated calls to
    this function has a covariance trajectory matching soft_update's applied to the same
    schedule, letting synthetic_generator.py report both the closed-form prediction and the
    realized sample statistics for the same run.

    Returns (e_new, Sigma_new).
    """
    u = np.asarray(u, dtype=float)
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        return e.copy(), Sigma.copy()
    u_hat = u / norm
    K = kalman_gain(Sigma, u_hat, sigma2)
    noise = rng.normal(0.0, np.sqrt(sigma2))
    innovation = float(u_hat @ e) + noise
    e_new = e - K * innovation
    Sigma_new = soft_update(Sigma, u_hat, sigma2)
    return e_new, Sigma_new


def reinject(Sigma: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Variance re-injection (A.5(ii); A.4 Remark 3's "source of the H2 sawtooth"): Sigma + Q."""
    return Sigma + Q


def reinject_sample(e: np.ndarray, Q_chol: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample-level counterpart to reinject: add N(0, Q) process noise, Q_chol = cholesky(Q)."""
    return e + Q_chol @ rng.standard_normal(e.shape[0])
