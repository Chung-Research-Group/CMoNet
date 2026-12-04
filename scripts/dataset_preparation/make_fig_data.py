"""Build the figure input tables (fig1_data.csv, fig_data_slim.csv) by adding the water K_H values to the filtered dataset.

Inputs are used by Figure 1 (K_H distribution) and Figures S3-S5 (textural properties, metals, topologies)."""
import argparse

import pandas as pd

SLIM_COLS = ["coreid", "KH_Label", "K_H(mmol/g) Pa)", "LCD (Å)", "PLD (Å)",
             "Density (g/cm3)", "ASA (m2/g)", "PV (cm3/g)", "VF"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="data/dataset/ASR_data_without_error_unlabeled_OMS.csv")
    p.add_argument("--water", default="data/raw/ASR_water.csv")
    p.add_argument("--outdir", default="data/dataset")
    a = p.parse_args()

    d = pd.read_csv(a.dataset)
    w = pd.read_csv(a.water)
    m = d.merge(w[["coreid", "K_H(mmol/g) Pa)", "KH_Classes"]], on="coreid", how="left")
    m.insert(1, "KH_Label", m["KH_Label_binary"])
    m = m[["coreid", "KH_Label"] + [c for c in m.columns if c not in ("coreid", "KH_Label")]]
    m.to_csv(f"{a.outdir}/fig1_data.csv", index=False)
    m[SLIM_COLS].to_csv(f"{a.outdir}/fig_data_slim.csv", index=False)
    print(f"Saved {a.outdir}/fig1_data.csv and fig_data_slim.csv ({len(m)} rows)")


if __name__ == "__main__":
    main()
