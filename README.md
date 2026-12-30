# CFG on MNIST

How does classifier-free guidance (CFG) change the digits a diffusion model generates? This repository compares two MNIST models over ten guidance weights and measures requested-digit agreement, diversity within each digit, and similarity to real MNIST images. The experiments adapt Figures 1 and 4 of [Ho and Salimans (2022)](https://arxiv.org/abs/2207.12598v1). The [report](CFG-MNIST.pdf) covers the derivation, experimental setup, and limitations.

![Paired samples of the digit 7 across guidance weights](results/ema_60ep_digit7_guidance.png)

## Run in Colab

1. Download the [notebook](notebooks/cfg_mnist_complete_reproduction.ipynb) and upload it to Google Colab.
2. Select **Runtime → Change runtime type → GPU**, then **Runtime → Run all**.
3. Use the displayed figures and CSV outputs, or download the `work.zip` exported by the last cell.

A fresh run downloads MNIST, trains both diffusion models and the evaluation classifier, and generates 44,000 images across the guidance sweep and clipping experiments, plus the sampling-range checks. The recorded run took about **1 hour 40 minutes on a T4**. To resume, upload your own `work.zip` to the Colab working directory before **Run all**. See the [archive instructions](artifacts/README.md).

## Method

- Both models use the same compact U-Net and train with labels dropped on 10% of examples. One trains for 12 epochs. The other trains separately for 60 epochs and uses an exponential moving average (EMA) of its weights.
- During sampling, the denoiser predicts noise twice, once with the requested digit and once without a label. CFG combines the predictions as `eps_c + w * (eps_c - eps_null)`. At `w = 0`, sampling still uses the requested digit.
- The main sweep uses 256 noise levels and 200 images per digit at each weight. The experiments reuse the same random draws across models and weights. The MNIST classifier scores samples after generation. See the [run configuration](results/config.json).

## Files

| Path | Contents |
| --- | --- |
| [CFG-MNIST.pdf](CFG-MNIST.pdf) | Final report. |
| [notebooks/](notebooks/) | Colab notebook for training, sampling, and evaluation, with saved outputs. |
| [results/](results/) | Evaluation CSVs, training histories, run settings, and figures. |
| [analysis/](analysis/) | CPU scripts and saved sample subsets for the report figures and paired bootstrap. |

## Reproduce the report analysis on CPU

From the repository root, run the following commands. The scripts use the saved results and sample subset. They write PDFs to `analysis/figures/` and print the matched-agreement distances and bootstrap interval.

```sh
python -m pip install -r analysis/requirements.txt
python analysis/plots.py
python analysis/forward.py
```

With the optional archive, `python analysis/plots.py artifacts/work.zip` reads the corresponding samples directly from that run.

## Results

Both diffusion models were evaluated by **the same classifier**, which scored **99.09%** on real MNIST test images. Each guidance value used 200 generated images per digit (2,000 total), with the same sampling noise for both models. See [summary.csv](results/summary.csv), [per_digit.csv](results/per_digit.csv), and the [comparison figure](results/model_comparison.png).

| Model | Guidance `w` | Requested-digit match | MNIST Fréchet ↓ |
| --- | ---: | ---: | ---: |
| 12 epochs | 0 | 90.7% | 60.57 |
| 12 epochs | 0.3 | 96.4% | 41.94 |
| 12 epochs | 0.5 | 98.2% | 42.32 |
| 60 epochs + EMA | 0 | 95.9% | 12.43 |
| 60 epochs + EMA | 0.3 | 99.3% | 23.21 |

The 12-epoch model's Fréchet score improves with small guidance; the longer-trained EMA model has its best measured score without guidance. Stronger guidance raises class match but eventually thickens or distorts digits. The [fixed-digit grids](results/baseline_12ep_digit7_guidance.png) show ten paired samples per weight, and the [training-loss plot](results/training_loss.png) shows both saved training histories.

The Fréchet reference uses **8,000 MNIST test images**. A fixed-seed, class-balanced set of the other **2,000 test images** gives a real-versus-real score of **8.78**; see [real_reference.csv](results/real_reference.csv). This is a finite-sample reference, not a mathematical lower bound. Our Fréchet and Inception-style scores use a digit classifier rather than ImageNet Inception features, so they are not numerically comparable with the paper's FID and IS.

A setting is excluded from aggregate quality metrics if any pixel is nonfinite or if more than 1% of pixels for any requested digit fall outside `[-1.2, 1.2]`. At `w=8`, the 12-epoch model fails for digits 0 and 3, with diagnostic classifier agreement of 99.9%. At `w=16`, its diagnostic agreement falls to 77.6% (digit 8: 2%). See [invalid_diagnostics.csv](results/invalid_diagnostics.csv). Clipping keeps pixels in range at high guidance, while feature scores remain poor. The [range test](results/sampling_range.csv) shows that sampling over `[-20, 20]` without clipping diverges for both models.

At 2,000 of 2,000 matched labels, the longer run (`w=1`) has 6.7% greater mean within-digit pixel distance and roughly half the Fréchet distance of the 12-epoch run (`w=2`). The paired 95% bootstrap interval for the absolute distance difference is approximately [0.0347, 0.0403] at those fixed weights and checkpoints.

The comparison combines changes in training length, EMA, and random seed. Each configuration was trained once.
