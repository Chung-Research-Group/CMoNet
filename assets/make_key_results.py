"""Bar chart of the test ROC-AUC for the README (values from paper/tables/Table1.csv)."""
import csv, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path):
    """Mean and SD of the ROC-AUC of each model from a table of the paper."""
    out = {}
    for r in csv.DictReader(open(path)):
        m = re.match(r"([\d.]+) \(([\d.]+)\)", r["ROC-AUC"])
        out[r["Model"]] = (float(m.group(1)), float(m.group(2)))
    return out

t1 = read("paper/tables/Table1.csv")
rows = [("CMoNet", t1["CMoNet (GCCA)"], "#2563eb"),
        ("PMTransformer", t1["PMTransformer"], "#9ca3af"),
        ("CGCNN", t1["CGCNN"], "#9ca3af"),
        ("Descriptor\nrandom forest", t1["Descriptor RF"], "#9ca3af"),
        ("MOFormer", t1["MOFormer"], "#9ca3af")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(6.6, 2.9), dpi=200)
y = range(len(rows))[::-1]
for yi, (name, (v, s), c) in zip(y, rows):
    ax.barh(yi, v - 0.5, left=0.5, height=0.62, color=c, xerr=s, error_kw=dict(ecolor="#374151", lw=1, capsize=3))
    ax.text(v + s + 0.008, yi, f"{v:.2f}", va="center", fontsize=11,
            fontweight="bold" if name == "CMoNet" else "normal", color="#111827")
ax.set_yticks(list(y), [r[0] for r in rows])
ax.get_yticklabels()[0].set_fontweight("bold")
ax.set_xlim(0.5, 0.92)
ax.set_xlabel("Test ROC-AUC (0.5 = random)")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
# equal white margins around the drawing, so the chart sits in the middle of the README
fig.savefig("assets/CMoNet_key_results.png", facecolor="white", bbox_inches="tight", pad_inches=0.15)
