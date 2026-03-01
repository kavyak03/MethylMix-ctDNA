#!/usr/bin/env python3
"""
ctDNA methylation algorithm prototyping demo (product-development scaffold)

Modes:
  1) simulate: generate toy region-level methylation counts, infer tumor fraction, QC, validate, export CSV.
  2) fit:      load real (or external) k/n matrices and run the same inference + QC + export.

Why this structure matters:
- Lets you keep the "modeling core" stable and plug in new datasets without rewriting code.
- Mirrors real product development: separate data ingestion from modeling + validation + reporting.

Inputs:
- k: methylated read counts per sample x region
- n: total read counts per sample x region

NOTE: This is a toy scaffold. Assay-specific steps (alignment, UMI consensus, methylation calling,
region aggregation, batch correction, LoD/clinical validation) are out of scope here.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


# -----------------------------
# Math utilities
# -----------------------------

def _lgamma(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.lgamma)(x)

def log_beta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _lgamma(a) + _lgamma(b) - _lgamma(a + b)

def log_choose(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    return _lgamma(n + 1) - _lgamma(k + 1) - _lgamma(n - k + 1)

def beta_binom_logpmf(k: np.ndarray, n: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return log_choose(n, k) + log_beta(k + a, (n - k) + b) - log_beta(a, b)


# -----------------------------
# Simulation
# -----------------------------

@dataclass
class SimConfig:
    n_regions: int = 800
    n_samples: int = 400
    frac_cases: float = 0.5

    mean_cov: float = 30.0
    cov_dispersion: float = 1.2

    frac_dmr: float = 0.15
    normal_mean: float = 0.25
    tumor_mean: float = 0.70
    mean_spread: float = 0.08

    conc_normal: float = 60.0
    conc_tumor: float = 40.0

    control_f: Tuple[float, float] = (0.0, 0.02)
    case_f: Tuple[float, float] = (0.01, 0.20)

    seed: int = 7


def simulate_dataset(cfg: SimConfig) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    nR, nS = cfg.n_regions, cfg.n_samples

    y = (rng.random(nS) < cfg.frac_cases).astype(int)

    is_dmr = (rng.random(nR) < cfg.frac_dmr)

    mu_n = np.clip(rng.normal(cfg.normal_mean, cfg.mean_spread, size=nR), 0.01, 0.99)
    mu_t = np.clip(rng.normal(cfg.normal_mean, cfg.mean_spread, size=nR), 0.01, 0.99)
    mu_t[is_dmr] = np.clip(rng.normal(cfg.tumor_mean, cfg.mean_spread, size=is_dmr.sum()), 0.01, 0.99)

    a_n = mu_n * cfg.conc_normal
    b_n = (1 - mu_n) * cfg.conc_normal
    a_t = mu_t * cfg.conc_tumor
    b_t = (1 - mu_t) * cfg.conc_tumor

    f_true = np.zeros(nS, dtype=float)
    f_true[y == 0] = rng.uniform(cfg.control_f[0], cfg.control_f[1], size=(y == 0).sum())
    f_true[y == 1] = rng.uniform(cfg.case_f[0], cfg.case_f[1], size=(y == 1).sum())

    log_cov = rng.normal(0.0, cfg.cov_dispersion, size=(nS, nR))
    cov_raw = np.exp(log_cov)
    cov = (cov_raw / cov_raw.mean()) * cfg.mean_cov
    n = np.clip(np.round(cov).astype(int), 1, None)

    z = (rng.random((nS, nR)) < f_true[:, None]).astype(int)

    p = np.empty((nS, nR), dtype=float)
    idx0 = (z == 0)
    idx1 = ~idx0

    p[idx0] = rng.beta(a_n[np.newaxis, :].repeat(nS, axis=0)[idx0],
                       b_n[np.newaxis, :].repeat(nS, axis=0)[idx0])
    p[idx1] = rng.beta(a_t[np.newaxis, :].repeat(nS, axis=0)[idx1],
                       b_t[np.newaxis, :].repeat(nS, axis=0)[idx1])

    k = rng.binomial(n=n, p=p)

    return {
        "k": k, "n": n, "y": y, "f_true": f_true,
        "a_n": a_n, "b_n": b_n, "a_t": a_t, "b_t": b_t,
        "is_dmr": is_dmr.astype(int),
    }


# -----------------------------
# Reference learning (optional): estimate Beta(a,b) from reference panels
# -----------------------------

def beta_moments_to_ab(mean: np.ndarray, var: np.ndarray, min_conc: float = 2.0, max_conc: float = 2000.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert mean/var of a Beta distribution into (a,b).
    Beta mean = a/(a+b); var = ab/((a+b)^2 (a+b+1))
    Solve for concentration c=a+b:
      var = mean(1-mean)/(c+1)  -> c = mean(1-mean)/var - 1
    Clamp to keep stable.
    """
    eps = 1e-8
    mean = np.clip(mean, eps, 1 - eps)
    var = np.clip(var, eps, None)
    conc = mean * (1 - mean) / var - 1.0
    conc = np.clip(conc, min_conc, max_conc)
    a = mean * conc
    b = (1 - mean) * conc
    return a, b


def fit_beta_from_reference(k_ref: np.ndarray, n_ref: np.ndarray, shrinkage: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate per-region Beta parameters from a reference panel of counts.

    Steps:
      - compute per-sample methylation rate p_sr = k/n
      - compute per-region mean and variance across reference samples
      - apply mild shrinkage of mean toward global mean to stabilize low-N reference panels
      - convert moments -> (a,b)

    This is intentionally simple (and defensible). In production you might use
    hierarchical shrinkage across regions or full Beta-Binomial MLE.
    """
    eps = 1e-8
    p = k_ref / np.clip(n_ref, 1, None)
    mu = p.mean(axis=0)
    var = p.var(axis=0)

    global_mu = float(mu.mean())
    mu_shrunk = (1 - shrinkage) * mu + shrinkage * global_mu

    a, b = beta_moments_to_ab(mu_shrunk, var + eps)
    return a, b


# -----------------------------
# EM: Beta–Binomial mixture (MAP)
# -----------------------------

def em_estimate_tumor_fraction(
    k: np.ndarray,
    n: np.ndarray,
    a_n: np.ndarray, b_n: np.ndarray,
    a_t: np.ndarray, b_t: np.ndarray,
    *,
    max_iter: int = 50,
    tol: float = 1e-6,
    f_init: float = 0.02,
    f_bounds: Tuple[float, float] = (1e-5, 0.6),
    prior_alpha: float = 1.1,
    prior_beta: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    nS, nR = k.shape
    ll_n = beta_binom_logpmf(k, n, a_n[None, :], b_n[None, :])
    ll_t = beta_binom_logpmf(k, n, a_t[None, :], b_t[None, :])

    f = np.full(nS, f_init, dtype=float)

    for _ in range(max_iter):
        f_prev = f.copy()

        log_num = np.log(np.clip(f, 1e-12, 1.0))[:, None] + ll_t
        log_alt = np.log(np.clip(1 - f, 1e-12, 1.0))[:, None] + ll_n

        m = np.maximum(log_num, log_alt)
        log_denom = m + np.log(np.exp(log_num - m) + np.exp(log_alt - m))
        r = np.exp(log_num - log_denom)

        sum_r = r.sum(axis=1)
        f = (sum_r + (prior_alpha - 1.0)) / (nR + (prior_alpha + prior_beta - 2.0))
        f = np.clip(f, f_bounds[0], f_bounds[1])

        if np.max(np.abs(f - f_prev)) < tol:
            break

    return f, r


# -----------------------------
# QC + features
# -----------------------------

def qc_flags(
    n: np.ndarray,
    f_hat: np.ndarray,
    *,
    qc_min_mean_cov: float = 15.0,
    qc_max_frac_low_cov: float = 0.50,
    qc_low_cov_reads: int = 10,
    qc_high_f_threshold: float = 0.20,
) -> Dict[str, np.ndarray]:
    mean_cov = n.mean(axis=1)
    frac_low_cov = (n < qc_low_cov_reads).mean(axis=1)
    flag_low_depth = mean_cov < qc_min_mean_cov
    flag_very_sparse = frac_low_cov > qc_max_frac_low_cov
    flag_high_f_low_depth = (f_hat > qc_high_f_threshold) & flag_low_depth
    return {
        "mean_cov": mean_cov,
        "frac_low_cov": frac_low_cov,
        "flag_low_depth": flag_low_depth,
        "flag_very_sparse": flag_very_sparse,
        "flag_high_f_low_depth": flag_high_f_low_depth,
    }


def build_features(k: np.ndarray, n: np.ndarray, r: np.ndarray) -> np.ndarray:
    eps = 1e-6
    meth_rate = k / np.clip(n, 1, None)

    wt_meth = (r * meth_rate).sum(axis=1) / (r.sum(axis=1) + eps)
    avg_r = r.mean(axis=1)
    var_meth = meth_rate.var(axis=1)
    frac_hi = (r > 0.8).mean(axis=1)
    mean_cov = n.mean(axis=1)
    frac_low_cov = (n < 10).mean(axis=1)

    return np.vstack([wt_meth, avg_r, var_meth, frac_hi, mean_cov, frac_low_cov]).T



def downsample_counts(k: np.ndarray, n: np.ndarray, factor: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Downsample coverage as a proxy for lower sequencing depth / lower cfDNA input.

    IMPORTANT: Preserve k' <= n' (methylated reads are a subset of total reads).
    Thinning k and n independently can yield k' > n' and break Beta-Binomial math.

    Implementation:
      1) n' ~ Binomial(n, factor)
      2) k' ~ Binomial(n', p_hat) where p_hat = k/n

    Guarantees: 0 <= k' <= n'
    """
    rng = np.random.default_rng(seed)
    factor = float(np.clip(factor, 0.0, 1.0))
    n_prime = rng.binomial(n=n, p=factor)

    p_hat = np.zeros_like(n, dtype=float)
    mask = n > 0
    p_hat[mask] = np.clip(k[mask] / n[mask], 0.0, 1.0)

    k_prime = rng.binomial(n=n_prime, p=p_hat)
    return k_prime.astype(int), n_prime.astype(int)



# -----------------------------
# Uncertainty: bootstrap CIs for f_hat
# -----------------------------

def bootstrap_fhat_ci(
    k: np.ndarray,
    n: np.ndarray,
    a_n: np.ndarray, b_n: np.ndarray,
    a_t: np.ndarray, b_t: np.ndarray,
    f_init: float,
    *,
    n_boot: int = 100,
    ci: Tuple[float, float] = (0.05, 0.95),
    seed: int = 0,
    max_iter: int = 50,
    prior_alpha: float = 1.1,
    prior_beta: float = 30.0,
    f_bounds: Tuple[float, float] = (1e-5, 0.6),
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    nS, nR = k.shape
    lo = np.zeros(nS, dtype=float)
    hi = np.zeros(nS, dtype=float)

    ll_n = beta_binom_logpmf(k, n, a_n[None, :], b_n[None, :])
    ll_t = beta_binom_logpmf(k, n, a_t[None, :], b_t[None, :])

    for s in range(nS):
        f_s = f_init
        fs: List[float] = []
        for _ in range(n_boot):
            idx = rng.integers(0, nR, size=nR)
            ll_n_s = ll_n[s, idx]
            ll_t_s = ll_t[s, idx]

            f = f_s
            for _ in range(max_iter):
                f_prev = f
                log_num = math.log(max(min(f, 1.0), 1e-12)) + ll_t_s
                log_alt = math.log(max(min(1 - f, 1.0), 1e-12)) + ll_n_s
                m = np.maximum(log_num, log_alt)
                r = np.exp(log_num - (m + np.log(np.exp(log_num - m) + np.exp(log_alt - m))))
                sum_r = float(r.sum())
                f = (sum_r + (prior_alpha - 1.0)) / (nR + (prior_alpha + prior_beta - 2.0))
                f = float(np.clip(f, f_bounds[0], f_bounds[1]))
                if abs(f - f_prev) < 1e-6:
                    break
            fs.append(f)
            f_s = f  # warm start
        fs_arr = np.array(fs, dtype=float)
        lo[s] = float(np.quantile(fs_arr, ci[0]))
        hi[s] = float(np.quantile(fs_arr, ci[1]))

    return lo, hi


# -----------------------------
# I/O helpers
# -----------------------------

def write_results_csv(
    out_csv: str,
    *,
    y: Optional[np.ndarray],
    f_true: Optional[np.ndarray],
    f_hat: np.ndarray,
    qc: Dict[str, np.ndarray],
    f_ci_lo: Optional[np.ndarray] = None,
    f_ci_hi: Optional[np.ndarray] = None,
) -> None:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    header = [
        "sample_id",
        "f_hat",
        "mean_cov",
        "frac_low_cov",
        "flag_low_depth",
        "flag_very_sparse",
        "flag_high_f_low_depth",
    ]
    if y is not None:
        header.insert(1, "label_case")
    if f_true is not None:
        header.insert(2 if y is not None else 1, "f_true")
    if f_ci_lo is not None and f_ci_hi is not None:
        header += ["f_hat_ci_lo", "f_hat_ci_hi"]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)

        for i in range(len(f_hat)):
            row = [i]
            if y is not None:
                row.append(int(y[i]))
            if f_true is not None:
                row.append(float(f_true[i]))
            row += [
                float(f_hat[i]),
                float(qc["mean_cov"][i]),
                float(qc["frac_low_cov"][i]),
                int(qc["flag_low_depth"][i]),
                int(qc["flag_very_sparse"][i]),
                int(qc["flag_high_f_low_depth"][i]),
            ]
            if f_ci_lo is not None and f_ci_hi is not None:
                row += [float(f_ci_lo[i]), float(f_ci_hi[i])]
            w.writerow(row)




def write_top_regions_csv(
    out_csv: str,
    *,
    k: np.ndarray,
    n: np.ndarray,
    responsibilities: np.ndarray,
    f_hat: np.ndarray,
    qc: Dict[str, np.ndarray],
    a_n: np.ndarray,
    b_n: np.ndarray,
    a_t: np.ndarray,
    b_t: np.ndarray,
    top_k: int = 25,
    sample_filter: str = "all",
    rank_by: str = "responsibility",
) -> None:
    """
    Write a compact, human-readable CSV listing the top tumor-like regions per sample.

    Ranking choices:
      - responsibility: posterior P(z=1 | data, f_hat) (depends on f_hat)
      - llr: log P(data | tumor) - log P(data | normal) (mixing-weight agnostic)

    Why LLR can be preferable at very low f_hat:
      - responsibilities incorporate the prior mixing weight f_hat, which can suppress r even
        when the region's raw evidence favors tumor.
      - LLR isolates per-region evidence and is often easier to interpret during assay iteration.

    Output columns:
      sample_id, region_rank, region_id, rank_metric, responsibility, llr, k, n, meth_rate, f_hat,
      flag_low_depth, flag_very_sparse, flag_high_f_low_depth
    """
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    # Decide which samples to export
    if sample_filter == "flagged":
        mask = qc["flag_low_depth"] | qc["flag_very_sparse"] | qc["flag_high_f_low_depth"]
        sample_ids = np.where(mask)[0]
    else:
        sample_ids = np.arange(k.shape[0])

    # Precompute LLR matrix (samples x regions)
    ll_n = beta_binom_logpmf(k, n, a_n[None, :], b_n[None, :])
    ll_t = beta_binom_logpmf(k, n, a_t[None, :], b_t[None, :])
    llr = ll_t - ll_n

    header = [
        "sample_id","region_rank","region_id","rank_metric","responsibility","llr",
        "k","n","meth_rate","f_hat",
        "flag_low_depth","flag_very_sparse","flag_high_f_low_depth"
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)

        for s in sample_ids:
            r_s = responsibilities[s]
            llr_s = llr[s]

            if rank_by == "llr":
                score = llr_s
                metric_name = "llr"
            else:
                score = r_s
                metric_name = "responsibility"

            idx = np.argsort(-score)[:top_k]
            for rank, rid in enumerate(idx, start=1):
                nn = int(n[s, rid])
                kk = int(k[s, rid])
                meth = float(kk / nn) if nn > 0 else float("nan")
                w.writerow([
                    int(s), int(rank), int(rid), metric_name,
                    float(r_s[rid]), float(llr_s[rid]),
                    kk, nn, meth, float(f_hat[s]),
                    int(qc["flag_low_depth"][s]), int(qc["flag_very_sparse"][s]), int(qc["flag_high_f_low_depth"][s]),
                ])


def save_npz(out_npz: str, **arrays: np.ndarray) -> None:
    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    np.savez_compressed(out_npz, **arrays)


def load_npz(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_counts_csv_long(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a long-form CSV with columns:
      sample_id, region_id, k, n
    Returns:
      k_mat, n_mat of shape (n_samples, n_regions)

    Assumptions:
      - sample_id and region_id are integer-like or can be mapped to indices
      - file contains all observed (sample,region) pairs (missing pairs assumed 0/0)
    """
    rows = []
    sample_ids = set()
    region_ids = set()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            s = int(r["sample_id"])
            g = int(r["region_id"])
            kk = int(float(r["k"]))
            nn = int(float(r["n"]))
            rows.append((s, g, kk, nn))
            sample_ids.add(s)
            region_ids.add(g)

    s_list = sorted(sample_ids)
    r_list = sorted(region_ids)
    s_index = {s:i for i,s in enumerate(s_list)}
    r_index = {r:i for i,r in enumerate(r_list)}

    k = np.zeros((len(s_list), len(r_list)), dtype=int)
    n = np.zeros((len(s_list), len(r_list)), dtype=int)
    for s, g, kk, nn in rows:
        k[s_index[s], r_index[g]] = kk
        n[s_index[s], r_index[g]] = nn
    n = np.clip(n, 0, None)
    k = np.clip(k, 0, None)
    return k, n


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ctDNA methylation demo: simulate or fit (Beta–Binomial EM + QC + reporting)")
    p.add_argument("--mode", choices=["simulate", "fit"], default="simulate")

    # shared
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--downsample", type=float, default=1.0, help="Downsample factor for coverage (1.0 = none)")
    p.add_argument("--out-csv", type=str, default="out/results.csv", help="Where to write results table")
    p.add_argument("--out-npz", type=str, default="", help="Optional: write arrays (f_hat, responsibilities, qc) to NPZ")
    p.add_argument("--export-top-regions-csv", type=str, default="", help="Optional: write per-sample top tumor-like regions to CSV")
    p.add_argument("--top-k-regions", type=int, default=25, help="How many top regions per sample to export")
    p.add_argument("--top-regions-rank", choices=["responsibility","llr"], default="responsibility",
                   help="Rank top regions by posterior responsibility or by log-likelihood ratio (tumor vs normal)")
    p.add_argument("--top-regions-sample-filter", choices=["all","flagged"], default="all", help="Export for all samples or only QC-flagged samples")

    # QC thresholds
    p.add_argument("--qc-min-mean-cov", type=float, default=15.0)
    p.add_argument("--qc-max-frac-low-cov", type=float, default=0.50)
    p.add_argument("--qc-low-cov-reads", type=int, default=10)
    p.add_argument("--qc-high-f-threshold", type=float, default=0.20)

    # bootstrap
    p.add_argument("--bootstrap-iters", type=int, default=0)
    p.add_argument("--bootstrap-ci-lo", type=float, default=0.05)
    p.add_argument("--bootstrap-ci-hi", type=float, default=0.95)

    # simulate-only
    p.add_argument("--n-samples", type=int, default=400)
    p.add_argument("--n-regions", type=int, default=800)

    # fit-only inputs
    grp = p.add_argument_group("fit-mode inputs")
    grp.add_argument("--input-npz", type=str, default="", help="NPZ containing k,n and optionally y,f_true,a_n,b_n,a_t,b_t")
    grp.add_argument("--input-csv-long", type=str, default="", help="Long-form CSV with sample_id,region_id,k,n")
    grp.add_argument("--normal-ref-npz", type=str, default="", help="NPZ with k,n for healthy reference panel (for estimating a_n,b_n)")
    grp.add_argument("--tumor-ref-npz", type=str, default="", help="NPZ with k,n for tumor reference panel (for estimating a_t,b_t)")
    grp.add_argument("--ref-shrinkage", type=float, default=0.02, help="Shrinkage for reference beta estimation (0-1)")

    return p.parse_args()


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # Load or simulate k/n (+ optional labels/true f and component params)
    y = None
    f_true = None

    if args.mode == "simulate":
        cfg = SimConfig(seed=args.seed, n_samples=args.n_samples, n_regions=args.n_regions)
        data = simulate_dataset(cfg)
        k, n = data["k"], data["n"]
        y, f_true = data["y"], data["f_true"]
        a_n, b_n, a_t, b_t = data["a_n"], data["b_n"], data["a_t"], data["b_t"]
        print(f"Simulated: n_samples={k.shape[0]}, n_regions={k.shape[1]}")
    else:
        if not args.input_npz and not args.input_csv_long:
            raise SystemExit("fit mode requires --input-npz or --input-csv-long")

        if args.input_npz:
            dat = load_npz(args.input_npz)
            k = dat["k"]
            n = dat["n"]
            if "y" in dat:
                y = dat["y"].astype(int)
            if "f_true" in dat:
                f_true = dat["f_true"].astype(float)

            # component params may or may not exist
            a_n = dat.get("a_n")
            b_n = dat.get("b_n")
            a_t = dat.get("a_t")
            b_t = dat.get("b_t")
        else:
            k, n = load_counts_csv_long(args.input_csv_long)
            a_n = b_n = a_t = b_t = None

        # If component params missing, try to estimate from reference panels
        if a_n is None or b_n is None:
            if not args.normal_ref_npz:
                raise SystemExit("fit mode: missing normal component params; provide a_n,b_n in --input-npz or set --normal-ref-npz")
            ref = load_npz(args.normal_ref_npz)
            a_n, b_n = fit_beta_from_reference(ref["k"], ref["n"], shrinkage=args.ref_shrinkage)

        if a_t is None or b_t is None:
            if not args.tumor_ref_npz:
                raise SystemExit("fit mode: missing tumor component params; provide a_t,b_t in --input-npz or set --tumor-ref-npz")
            ref = load_npz(args.tumor_ref_npz)
            a_t, b_t = fit_beta_from_reference(ref["k"], ref["n"], shrinkage=args.ref_shrinkage)

        print(f"Loaded: n_samples={k.shape[0]}, n_regions={k.shape[1]}")

    # Optional downsampling
    if args.downsample < 1.0:
        k, n = downsample_counts(k, n, factor=args.downsample, seed=args.seed + 101)
    # Safety: ensure consistent counts after transforms
    k = np.minimum(k, n)


    # Fit tumor fraction + responsibilities
    f_hat, resp = em_estimate_tumor_fraction(k, n, a_n, b_n, a_t, b_t)

    # QC + features
    qc = qc_flags(
        n, f_hat,
        qc_min_mean_cov=args.qc_min_mean_cov,
        qc_max_frac_low_cov=args.qc_max_frac_low_cov,
        qc_low_cov_reads=args.qc_low_cov_reads,
        qc_high_f_threshold=args.qc_high_f_threshold,
    )

    # Evaluate classifier only if labels exist
    auc_mean = auc_sd = None
    if y is not None:
        X = build_features(k, n, resp)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        aucs: List[float] = []
        for tr, te in cv.split(X, y):
            clf = LogisticRegression(penalty="l2", C=1.0, max_iter=500)
            clf.fit(X[tr], y[tr])
            p_hat = clf.predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p_hat))
        auc_mean = float(np.mean(aucs))
        auc_sd = float(np.std(aucs))

    # Optional bootstrap CIs
    f_lo = f_hi = None
    if args.bootstrap_iters and args.bootstrap_iters > 0:
        f_lo, f_hi = bootstrap_fhat_ci(
            k, n, a_n, b_n, a_t, b_t,
            f_init=float(np.median(f_hat)),
            n_boot=args.bootstrap_iters,
            ci=(args.bootstrap_ci_lo, args.bootstrap_ci_hi),
            seed=args.seed + 202,
        )

    # Print summary
    print("\n=== Summary ===")
    print(f"mode={args.mode} seed={args.seed} downsample={args.downsample:.2f}")
    print(f"corr(f_true,f_hat) = {np.corrcoef(f_true, f_hat)[0,1]:.3f}" if f_true is not None else "f_true not provided")
    if auc_mean is not None:
        print(f"CV AUC (LogReg on engineered features) = {auc_mean:.3f} ± {auc_sd:.3f}")
    print("\n=== QC summary (prototype thresholds) ===")
    print(f"Mean coverage: median={np.median(qc['mean_cov']):.1f}, 10th pct={np.quantile(qc['mean_cov'],0.1):.1f}")
    print(f"Frac low-coverage regions (<{args.qc_low_cov_reads} reads): median={np.median(qc['frac_low_cov']):.2f}")
    print(f"Flag low depth (<{args.qc_min_mean_cov} mean reads): {qc['flag_low_depth'].mean()*100:.1f}% of samples")
    print(f"Flag very sparse (>{args.qc_max_frac_low_cov:.2f} regions low cov): {qc['flag_very_sparse'].mean()*100:.1f}% of samples")
    print(f"Flag high f + low depth: {qc['flag_high_f_low_depth'].mean()*100:.1f}% of samples")

    # Write CSV
    write_results_csv(
        args.out_csv,
        y=y,
        f_true=f_true,
        f_hat=f_hat,
        qc=qc,
        f_ci_lo=f_lo,
        f_ci_hi=f_hi,
    )
    print(f"\nWrote results table: {args.out_csv}")

    # Optional: export top tumor-like regions per sample
    if args.export_top_regions_csv:
        write_top_regions_csv(
            args.export_top_regions_csv,
            k=k,
            n=n,
            responsibilities=resp,
            f_hat=f_hat,
            qc=qc,
            a_n=a_n,
            b_n=b_n,
            a_t=a_t,
            b_t=b_t,
            top_k=args.top_k_regions,
            sample_filter=args.top_regions_sample_filter,
            rank_by=args.top_regions_rank,
        )
        print(f"Wrote top-regions CSV: {args.export_top_regions_csv}")

    # Optional NPZ artifact (includes responsibilities for debugging)
    if args.out_npz:
        arrays = {
            "f_hat": f_hat,
            "mean_cov": qc["mean_cov"],
            "frac_low_cov": qc["frac_low_cov"],
            "flag_low_depth": qc["flag_low_depth"].astype(int),
            "flag_very_sparse": qc["flag_very_sparse"].astype(int),
            "flag_high_f_low_depth": qc["flag_high_f_low_depth"].astype(int),
            "responsibilities": resp,
        }
        if y is not None:
            arrays["y"] = y
        if f_true is not None:
            arrays["f_true"] = f_true
        if f_lo is not None and f_hi is not None:
            arrays["f_hat_ci_lo"] = f_lo
            arrays["f_hat_ci_hi"] = f_hi
        save_npz(args.out_npz, **arrays)
        print(f"Wrote NPZ artifact: {args.out_npz}")


if __name__ == "__main__":
    main()
