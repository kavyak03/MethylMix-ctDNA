# ctDNA methylation algorithm prototyping demo (Beta–Binomial EM + QC + validation)

This repo is a **Senior Bioinformatics Scientist–style** artifact designed to look and feel like diagnostics product development:

- model count noise correctly (**Beta–Binomial**)
- estimate a biologically meaningful latent quantity (**tumor fraction**)
- expose intermediate evidence (**responsibilities**) for debugging/assay iteration
- add **QC gates** (depth/sparsity + brittle-mode flags)
- validate robustness (downsampling) and optionally quantify uncertainty (bootstrap)
- produce stakeholder-friendly outputs (CSV/NPZ)

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Mode 1: simulate (default)

```bash
python ctdna_methylation_methoddev_demo.py --mode simulate
```

Useful knobs:

```bash
python ctdna_methylation_methoddev_demo.py --n-samples 600 --n-regions 1200 --seed 11
python ctdna_methylation_methoddev_demo.py --downsample 0.5
python ctdna_methylation_methoddev_demo.py --bootstrap-iters 80
```

Outputs:
- `out/results.csv` (by default)
- optional NPZ artifact if you pass `--out-npz out/artifacts.npz`

---

## Mode 2: fit (plug in real k/n counts)

### Input option A: NPZ (recommended)

Create an NPZ containing at least:
- `k`: int array shape `(n_samples, n_regions)`
- `n`: int array shape `(n_samples, n_regions)`

Optional:
- `y`: labels (0/1) for evaluation
- `f_true`: known tumor fraction (e.g., spike-ins)
- `a_n,b_n,a_t,b_t`: component Beta params per region (shape `(n_regions,)`)

Run:

```bash
python ctdna_methylation_methoddev_demo.py --mode fit --input-npz path/to/counts.npz
```

### If you *don't* have component parameters

Provide reference panels so the script can estimate Beta params per region:

- `--normal-ref-npz`: NPZ with `k,n` for a healthy cfDNA panel
- `--tumor-ref-npz`: NPZ with `k,n` for a tumor/tumor-enriched reference

```bash
python ctdna_methylation_methoddev_demo.py --mode fit   --input-npz path/to/counts.npz   --normal-ref-npz path/to/normal_ref.npz   --tumor-ref-npz path/to/tumor_ref.npz
```

(Internally this uses a simple moments-based Beta fit with mild shrinkage; in production you’d likely use hierarchical shrinkage or MLE.)

### Input option B: long-form CSV

CSV columns:
- `sample_id` (int)
- `region_id` (int)
- `k` (int)
- `n` (int)

```bash
python ctdna_methylation_methoddev_demo.py --mode fit --input-csv-long counts_long.csv   --normal-ref-npz normal_ref.npz --tumor-ref-npz tumor_ref.npz
```

---


**Note on downsampling:** This repo downsamples total coverage and then samples methylated reads conditional on downsampled coverage to preserve `k <= n` (important for Beta–Binomial math).

## Outputs

### CSV (stakeholder friendly)

Default: `out/results.csv`

Contains:
- `f_hat` (tumor fraction estimate)
- coverage/sparsity QC metrics + flags
- optional `f_hat_ci_lo/hi` if bootstrap enabled
- optional `label_case` and `f_true` if provided

### NPZ artifact (debug friendly)

If you set `--out-npz out/artifacts.npz`, it also stores:
- `responsibilities` matrix (n_samples x n_regions), i.e. tumor posterior per region
- QC arrays + flags
- optional CI arrays, labels, etc.

---

## EM recap (what’s being fit)

Latent indicator per sample `s`, region `r`:
- `z_sr = 1` tumor-like
- `z_sr = 0` normal-like

Observed:
- `k_sr` methylated reads out of `n_sr` total

Likelihood:
- if `z_sr=0`: `k_sr ~ BetaBinomial(n_sr; a_n[r], b_n[r])`
- if `z_sr=1`: `k_sr ~ BetaBinomial(n_sr; a_t[r], b_t[r])`

Mixture:
- `z_sr ~ Bernoulli(f_s)` where `f_s` is per-sample tumor fraction

**E-step:** responsibilities  
`r_sr = P(z_sr=1 | k_sr, n_sr, f_s)`

**M-step:** MAP update for `f_s` (Beta prior)  
`f_s <- (sum_r r_sr + (alpha-1)) / (R + (alpha+beta-2))`

---


## Export top tumor-like regions (debug + evidence artifact)

Instead of exporting a huge responsibilities matrix, you can write a compact CSV with the **top tumor-like regions per sample** (ranked by responsibility). This is useful for:
- understanding what drives calls
- reviewing “evidence” with collaborators
- iterating on region panels / marker sets

```bash
python ctdna_methylation_methoddev_demo.py   --export-top-regions-csv out/top_regions.csv   --top-k-regions 25
```

Export only for QC-flagged samples:

```bash
python ctdna_methylation_methoddev_demo.py   --export-top-regions-csv out/top_regions_flagged.csv   --top-regions-sample-filter flagged
```

### Rank by log-likelihood ratio (LLR)

When tumor fraction is extremely low, *responsibilities* can be suppressed by the mixing weight `f_hat`.
If you want to rank regions by **raw per-region evidence** (tumor vs normal), use:

```bash
python ctdna_methylation_methoddev_demo.py   --export-top-regions-csv out/top_regions_llr.csv   --top-regions-rank llr
```

This ranks by:
`LLR = log P(k|tumor) - log P(k|normal)` (Beta–Binomial likelihoods),
which is often easier to interpret during marker/QC iteration.

## License

MIT
