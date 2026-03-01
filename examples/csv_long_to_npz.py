#!/usr/bin/env python3
"""
Helper: convert long-form CSV (sample_id, region_id, k, n) into NPZ with k,n matrices.

Usage:
  python examples/csv_long_to_npz.py --in counts_long.csv --out counts.npz
"""
import argparse, csv
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    args = ap.parse_args()

    rows = []
    s_ids, r_ids = set(), set()
    with open(args.inp, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            s = int(row["sample_id"])
            r = int(row["region_id"])
            k = int(float(row["k"]))
            n = int(float(row["n"]))
            rows.append((s,r,k,n))
            s_ids.add(s); r_ids.add(r)

    s_list = sorted(s_ids)
    r_list = sorted(r_ids)
    s_map = {s:i for i,s in enumerate(s_list)}
    r_map = {r:i for i,r in enumerate(r_list)}

    k_mat = np.zeros((len(s_list), len(r_list)), dtype=int)
    n_mat = np.zeros((len(s_list), len(r_list)), dtype=int)
    for s,r,k,n in rows:
        k_mat[s_map[s], r_map[r]] = k
        n_mat[s_map[s], r_map[r]] = n

    np.savez_compressed(args.out, k=k_mat, n=n_mat)
    print(f"Wrote {args.out} with shapes k={k_mat.shape}, n={n_mat.shape}")

if __name__ == "__main__":
    main()
