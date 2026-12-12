"""LIME for ResNet-18 image classification, with superpixels as features."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.segmentation import mark_boundaries, slic
from sklearn.linear_model import Ridge

from common import (DEVICE, MEAN, RESULTS_DIR, load_labels, load_model,
                    load_samples, normalize)

N_SEGMENTS = 50       # requested from SLIC; the actual number can differ
COMPACTNESS = 10.0
N_SAMPLES = 2000
KERNEL_WIDTH = 0.25   # sigma of the exponential kernel
RIDGE_ALPHA = 1.0
TOP_K = 5
SEEDS = [0, 1, 2]     # the first seed gives the reported explanation


def segment(image):
    # Split a 3x224x224 image into superpixels labelled 0 tod-1
    segments = slic(image.permute(1, 2, 0).numpy(), n_segments=N_SEGMENTS,
                    compactness=COMPACTNESS, sigma=1, start_label=0)
    _, segments = np.unique(segments, return_inverse=True)
    return segments.reshape(image.shape[1:])


@torch.no_grad()
def predict(model, image, segments, z, batch_size=256):
    image = image.to(DEVICE)
    segments = torch.from_numpy(segments).to(DEVICE)
    baseline = torch.tensor(MEAN, device=DEVICE).view(3, 1, 1)
    z = torch.from_numpy(z).to(DEVICE).bool()
    probs = []
    for batch in z.split(batch_size):
        keep = batch[:, segments].unsqueeze(1)
        perturbed = torch.where(keep, image, baseline)
        probs.append(model(normalize(perturbed)).softmax(dim=1).cpu())
    return torch.cat(probs).numpy()


def kernel(z):
    """pi(z) = exp(-D(z)^2 / sigma^2), D = cosine distance to the all-ones z."""
    distance = 1.0 - np.sqrt(z.mean(axis=1))
    return np.exp(-(distance ** 2) / KERNEL_WIDTH ** 2)


def explain(model, image, segments, target, seed):
    """Fit the local linear surrogate; return its weights and weighted R^2."""
    d = segments.max() + 1
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, size=(N_SAMPLES, d))
    z[0] = 1  # the unperturbed image
    y = predict(model, image, segments, z)[:, target]
    weights = kernel(z)
    surrogate = Ridge(alpha=RIDGE_ALPHA).fit(z, y, sample_weight=weights)
    return surrogate.coef_, surrogate.score(z, y, sample_weight=weights)


def top_positive(coef):
    order = np.argsort(coef)[::-1][:TOP_K]
    return order[coef[order] > 0]


def deletion_check(model, image, segments, target, top, n_random=100):
    """Probability after removing the top superpixels vs. random ones."""
    d = segments.max() + 1
    rng = np.random.default_rng(123)
    z = np.ones((1 + n_random, d), dtype=np.int64)
    z[0, top] = 0
    for row in z[1:]:
        row[rng.choice(d, size=len(top), replace=False)] = 0
    probs = predict(model, image, segments, z)[:, target]
    return float(probs[0]), float(probs[1:].mean())


def mean_jaccard(sets):
    scores = [len(a & b) / len(a | b)
              for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean(scores))


def plot_row(axes, image, segments, coef, title):
    rgb = image.permute(1, 2, 0).numpy()
    top = top_positive(coef)
    mask = np.isin(segments, top)[..., None]
    only_top = np.where(mask, rgb, 0.25 * rgb + 0.75)  # fade the rest
    limit = np.abs(coef).max()

    axes[0].imshow(rgb)
    axes[0].set_title(title, fontsize=10)
    axes[1].imshow(mark_boundaries(rgb, segments))
    axes[1].set_title(f"{segments.max() + 1} superpixels", fontsize=10)
    axes[2].imshow(only_top)
    axes[2].set_title(f"top {len(top)} positive", fontsize=10)
    axes[3].imshow(rgb.mean(axis=2), cmap="gray")
    heat = axes[3].imshow(coef[segments], cmap="RdBu_r", vmin=-limit,
                          vmax=limit, alpha=0.7)
    axes[3].set_title("surrogate weights", fontsize=10)
    plt.colorbar(heat, ax=axes[3], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.axis("off")


def run(model, labels, samples, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, rows = plt.subplots(len(samples), 4, squeeze=False,
                             figsize=(14, 3.3 * len(samples)))
    report = []
    for axes, (name, image) in zip(rows, samples):
        segments = segment(image)
        d = int(segments.max() + 1)
        probs = predict(model, image, segments, np.ones((1, d), dtype=np.int64))[0]
        target = int(probs.argmax())

        fits = [explain(model, image, segments, target, s) for s in SEEDS]
        coef, r2 = fits[0]
        top = top_positive(coef)
        removed_top, removed_random = deletion_check(
            model, image, segments, target, top)
        entry = {
            "image": name,
            "predicted": labels[target],
            "probability": float(probs[target]),
            "superpixels": d,
            "weighted_r2": float(r2),
            "top_jaccard_over_seeds": mean_jaccard(
                [set(top_positive(c).tolist()) for c, _ in fits]),
            "prob_without_top": removed_top,
            "prob_without_random": removed_random,
        }
        report.append(entry)
        print(json.dumps(entry))
        plot_row(axes, image, segments, coef,
                 f"{labels[target]} (p = {probs[target]:.3f})")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lime.png"), dpi=150)
    plt.close(fig)
    with open(os.path.join(out_dir, "lime.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    torch.manual_seed(0)
    run(load_model(), load_labels(), load_samples(), RESULTS_DIR)
