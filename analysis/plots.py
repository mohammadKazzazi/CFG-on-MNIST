"""Run with Project/artifacts/work.zip as the first argument, or with the bundled excerpt."""
from pathlib import Path
import numpy as np
import sys
import csv
import io
import zipfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
figdir = root / "figures"
figdir.mkdir(exist_ok=True)


def read(name):
    with (root.parent / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


summary = read("summary")
digits = read("per_digit")
models = ["baseline_12ep", "ema_60ep"]
labels = ["12 epochs", "60 epochs + EMA"]
colors = ["#235b91", "#b74719"]


def samples(archive, m, w, clipped=False):
    # Read the contiguous float32 pixel and int64 label arrays in these specific torch archives.
    tag = str(float(w)).replace(".", "p") + ("_clipped" if clipped else "")
    name = f"samples_w_{tag}"
    with zipfile.ZipFile(
        io.BytesIO(archive.read(f"work/cfg_final/{models[m]}/{name}.pt"))
    ) as z:
        x = np.frombuffer(z.read(name + "/data/0"), dtype="<f4").reshape(
            10, 200, 28, 28
        )
        y = np.frombuffer(z.read(name + "/data/1"), dtype="<i8")
        assert np.array_equal(y, np.repeat(np.arange(10), 200))
        return x


if len(sys.argv) > 1:
    with zipfile.ZipFile(sys.argv[1]) as archive:
        grid = np.array([samples(archive, 1, w)[7, :8] for w in (0, 0.3, 1, 4, 8)])
        failures = np.array(
            [
                samples(archive, 0, w, cl)[[0, 3, 8, 9], :2].reshape(8, 28, 28)
                for w, cl in [(0, False), (16, False), (16, True)]
            ]
        )
        matched = np.array([samples(archive, 0, 2), samples(archive, 1, 1)])
        data = dict(grid=grid, failures=failures, matched=matched)
else:
    data = np.load(root / "excerpt.npz", allow_pickle=False)
dists = np.array(
    [
        [squareform(pdist(x.reshape(200, -1)) / 28) for x in model]
        for model in data["matched"]
    ]
)
D = dists.sum((2, 3)) / (200 * 199)
for i in range(2):
    ref = [
        float(r["pixel_distance"])
        for r in digits
        if r["model"] == models[i]
        and float(r["w"]) == [2, 1][i]
        and r["setting"] == "main"
    ]
    assert np.allclose(ref, D[i], atol=1e-6)
delta = D[1] - D[0]
print("mean distances, differences", D.mean(1), delta)
# Resample matched indices within each digit, keeping each requested class equally represented.
rng = np.random.default_rng(42)
B = 5000
boot = np.zeros(B)
for diff in dists[1] - dists[0]:
    counts = rng.multinomial(200, np.full(200, 1 / 200), size=B).astype(float)
    boot += ((counts @ diff) * counts).sum(1) / (10 * 200 * 199)
print("paired bootstrap 95% percentiles", np.quantile(boot, [0.025, 0.975]))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#69737c",
        "axes.linewidth": 0.6,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "text.color": "#162430",
        "axes.labelcolor": "#162430",
    }
)


def save(fig, name):
    fig.savefig(
        figdir / (name + ".pdf"), bbox_inches="tight", pad_inches=0.024, dpi=350
    )
    plt.close(fig)


def matrix(images, rows, name, heads=None):
    n = len(rows)
    fig, ax = plt.subplots(figsize=(3.01, n * 0.365))
    for j, row in enumerate(images):
        for k, im in enumerate(row):
            ax.imshow(
                im,
                extent=(k + 0.025, k + 0.975, n - j - 0.975, n - j - 0.025),
                cmap="gray",
                vmin=-1,
                vmax=1,
                interpolation="none",
            )
        ax.text(-0.12, n - j - 0.5, rows[j], va="center", ha="right", fontsize=8)
    if heads:
        for k, h in enumerate(heads):
            ax.text(2 * k + 1, n + 0.13, h, va="bottom", ha="center", fontsize=8)
    ax.set(xlim=(0, 8), ylim=(0, n), aspect="equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, name)


matrix(data["grid"], [r"$w=0$", r"$0.3$", r"$1$", r"$4$", r"$8$"], "sevens")
matrix(
    data["failures"],
    ["$w=0$", "$16$", "$16$, clip"],
    "limits",
    ["Digit 0", "Digit 3", "Digit 8", "Digit 9"],
)
fig, axs = plt.subplots(1, 2, figsize=(7.05, 2.25))
fig.subplots_adjust(left=0.07, right=0.982, top=0.81, bottom=0.19, wspace=0.29)
for i, m in enumerate(models):
    rows = [
        r
        for r in summary
        if r["model"] == m and r["valid"] == "True" and r["setting"] == "main"
    ]
    for j, (ax, x, y) in enumerate(
        zip(
            axs,
            ["pixel_distance", "mnist_inception_style"],
            ["class_match", "mnist_frechet"],
        )
    ):
        X, Y = [[float(r[k]) for r in rows] for k in (x, y)]
        ax.plot(
            X,
            Y,
            color=colors[i],
            lw=1.45,
            marker=["o", "s"][i],
            ms=4.5,
            mec="white",
            mew=0.5,
            label=labels[i],
        )
        offsets = [
            [
                {0: (-15, 0), 0.3: (-18, -2), 2: (-8, -14), 4: (-3, -14)},
                {0: (-14, 0), 0.3: (6, 4), 1: (-2, 6), 8: (-1, 6)},
            ],
            [{0: (-2, 6), 0.3: (-6, 6), 4: (-12, 0)}, {0: (-16, 2), 8: (-12, -1)}],
        ][j][i]
        for x1, y1, r in zip(X, Y, rows):
            w = float(r["w"])
            if w in offsets:
                ax.annotate(
                    f"{w:g}",
                    (x1, y1),
                    xytext=offsets[w],
                    textcoords="offset points",
                    color=colors[i],
                    fontsize=7.2,
                )
for ax in axs:
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.5, color="#d9e0e4")
axs[0].set(
    xlabel="Within-digit pixel distance",
    ylabel="Requested-digit match",
    ylim=(0.899, 1.016),
    xlim=(0.527, 0.636),
    yticks=[0.9, 0.925, 0.95, 0.975, 1],
)
axs[0].yaxis.set_major_formatter(PercentFormatter(1, 1))
axs[1].set(
    xlabel="MNIST Inception-style score",
    ylabel="MNIST Fréchet distance",
    xlim=(9.27, 10.04),
    ylim=(0, 335),
    yticks=[0, 80, 160, 240, 320],
)
axs[1].axhline(
    float(read("real_reference")[0]["mnist_frechet"]),
    color="#687783",
    lw=0.8,
    ls="--",
    label="Real vs. real",
)
fig.legend(
    *axs[1].get_legend_handles_labels(),
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.52, 1.005),
    handlelength=2,
)
save(fig, "tradeoff")
fig, ax = plt.subplots(figsize=(3.33, 1.48))
ax.bar(
    np.arange(10),
    delta,
    color=[colors[1] if v > 0 else colors[0] for v in delta],
    width=0.68,
)
ax.axhline(0, c="#3a4752", lw=0.7)
ax.set(
    xticks=np.arange(10),
    xlabel="Requested digit",
    ylabel="Change in distance",
    yticks=[-0.02, 0, 0.02, 0.04, 0.06, 0.08],
    ylim=(-0.031, 0.095),
    xlim=(-0.6, 9.6),
)
ax.set_axisbelow(True)
ax.grid(axis="y", lw=0.5, color="#d9e0e4")
fig.subplots_adjust(left=0.17, right=0.99, top=0.99, bottom=0.27)
save(fig, "digits")
