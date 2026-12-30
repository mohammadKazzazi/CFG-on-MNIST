"""Illustrate a forward diffusion path using a generated seven as the clean input."""
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
x = np.load(root / "excerpt.npz", allow_pickle=False)["grid"][2, 4].astype("float64")
rng = np.random.default_rng(42)
path = [x]
titles = ["Clean"]
previous = 1.0
for lam in (3, 1, -1, -5):
    alpha = np.sqrt(1 / (1 + np.exp(-lam)))
    ratio = alpha / previous
    path.append(ratio * path[-1] + np.sqrt(1 - ratio**2) * rng.normal(size=x.shape))
    previous = alpha
    titles.append(r"$\lambda=" + str(lam) + "$")
fig, axes = plt.subplots(1, len(path), figsize=(3.4, 0.89))
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.25, wspace=0.09)
for ax, z, label in zip(axes, path, titles):
    ax.imshow(z, cmap="gray", vmin=-1, vmax=1, interpolation="none")
    ax.set_axis_off()
    ax.text(
        0.5,
        -0.105,
        label,
        ha="center",
        va="top",
        transform=ax.transAxes,
        color="#162430",
    )
figdir = root / "figures"
figdir.mkdir(exist_ok=True)
fig.savefig(figdir / "forward.pdf", bbox_inches="tight", pad_inches=0.02)
