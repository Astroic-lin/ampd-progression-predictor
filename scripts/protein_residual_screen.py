"""Screen protein features against the residual of a process-only model.

This is exploratory: it asks whether any CSF protein explains what the visit-process
model misses. It is not a final model and does not use test labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


def load_protein_matrix(root: str) -> pd.DataFrame:
    pr = pd.read_csv(Path(root) / "train_proteins.csv")
    wide = pr.pivot_table(index="visit_id", columns="UniProt", values="NPX", aggfunc="mean")
    wide = wide.reindex(sorted(wide.columns), axis=1)
    return np.log1p(wide)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True, help="process-only oof.csv")
    ap.add_argument("--root", default="amp_data")
    ap.add_argument("--out", default="runs/protein_residual_screen")
    ap.add_argument("--min-n", type=int, default=50)
    args = ap.parse_args()

    oof = pd.read_csv(args.oof)
    prot = load_protein_matrix(args.root)
    X = prot.reindex(oof["visit_id"]).reset_index(drop=True)
    df = pd.concat([oof.reset_index(drop=True), X.add_prefix("prot_")], axis=1)
    df["resid"] = df["y_true"] - df["y_pred"]
    print("rows", len(df), "proteins", X.shape[1], "base visits", df.visit_id.nunique())

    rows = []
    for (target, horizon), g in df.groupby(["target", "horizon"]):
        for c in prot.columns:
            sub = g[[f"prot_{c}", "resid"]].dropna()
            if len(sub) < args.min_n or sub[f"prot_{c}"].nunique() < 3:
                continue
            rho, p = spearmanr(sub[f"prot_{c}"], sub["resid"])
            if not np.isfinite(rho):
                continue
            rows.append(
                {
                    "target": target,
                    "horizon": int(horizon),
                    "protein": c,
                    "n": int(len(sub)),
                    "rho": float(rho),
                    "p": float(p),
                }
            )
    res = pd.DataFrame(rows)
    if res.empty:
        print("no tests")
        return
    res["q"] = multipletests(res["p"].values, method="fdr_bh")[1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "tests.csv", index=False)

    agg = (
        res.groupby("protein")
        .agg(
            mean_rho=("rho", "mean"),
            mean_abs_rho=("rho", lambda s: float(np.mean(np.abs(s)))),
            max_abs_rho=("rho", lambda s: float(np.max(np.abs(s)))),
            min_q=("q", "min"),
            n_sig=("q", lambda s: int((s < 0.05).sum())),
            n_tests=("rho", "size"),
        )
        .reset_index()
        .sort_values("mean_abs_rho", ascending=False)
    )
    agg.to_csv(out / "proteins.csv", index=False)
    print(agg.head(20).to_string(index=False))
    print("wrote", out / "tests.csv", "and", out / "proteins.csv")


if __name__ == "__main__":
    main()
