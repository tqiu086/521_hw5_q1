"""SmoothGrad for ResNet-18 image classification."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (DEVICE, RESULTS_DIR, load_labels, load_model,
                    load_samples, normalize)

N_SAMPLES = 200
BATCH_SIZE = 50
NOISE_LEVEL = 0.15
COMPARE_IMAGE = "mountain_bike.JPEG"
SEED = 0


def gradient(model, batch, target):
    """Gradient of the target class score (logit) for each input in batch."""
    batch = batch.clone().requires_grad_(True)
    score = model(batch)[:, target].sum()
    return torch.autograd.grad(score, batch)[0]


def smoothgrad(model, x, target, seed, n=N_SAMPLES, noise_level=NOISE_LEVEL):
    # Average of the gradients at n Gaussian perturbations of x
    generator = torch.Generator(device=x.device).manual_seed(seed)
    sigma = noise_level * (x.max() - x.min())
    noise = torch.randn((n, *x.shape), generator=generator, device=x.device)
    grads = [gradient(model, x + sigma * batch, target)
             for batch in noise.split(BATCH_SIZE)]
    return torch.cat(grads).mean(dim=0)


def saliency(grad):
    return grad.abs().sum(dim=0).cpu().numpy()


def to_display(sal):
    return np.clip(sal / np.percentile(sal, 99), 0, 1)


def show(ax, image, title, **kwargs):
    ax.imshow(image, **kwargs)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model = load_model()
    labels = load_labels()
    samples = load_samples()

    fig, rows = plt.subplots(len(samples), 3, figsize=(9.5, 3.2 * len(samples)))
    report = []
    for axes, (name, image) in zip(rows, samples):
        x = normalize(image).to(DEVICE)
        with torch.no_grad():
            probs = model(x[None]).softmax(dim=1)[0]
        target = int(probs.argmax())

        smooth = saliency(smoothgrad(model, x, target, SEED))
        plain = saliency(gradient(model, x[None], target)[0])
        other = saliency(smoothgrad(model, x, target, SEED + 1))

        entry = {
            "image": name,
            "predicted": labels[target],
            "probability": float(probs[target]),
            "correlation_between_seeds":
                float(np.corrcoef(smooth.ravel(), other.ravel())[0, 1]),
        }
        report.append(entry)
        print(json.dumps(entry))

        rgb = image.permute(1, 2, 0).numpy()
        gray = rgb.mean(axis=2)
        heat = to_display(smooth)
        weight = heat[..., None]
        overlay = ((1 - weight) * 0.6 * gray[..., None]
                   + weight * np.array([1.0, 0.85, 0.0]))
        show(axes[0], rgb, f"{labels[target]} (p = {float(probs[target]):.3f})")
        show(axes[1], heat, "SmoothGrad", cmap="gray", vmin=0, vmax=1)
        show(axes[2], overlay, "SmoothGrad on the input")

        if name == COMPARE_IMAGE:
            cmp_fig, cmp_axes = plt.subplots(1, 3, figsize=(12, 4.3))
            show(cmp_axes[0], rgb, f"input: {labels[target]}")
            show(cmp_axes[1], to_display(plain), "plain gradient",
                 cmap="gray", vmin=0, vmax=1)
            show(cmp_axes[2], heat,
                 f"SmoothGrad (n = {N_SAMPLES}, noise {NOISE_LEVEL:.0%})",
                 cmap="gray", vmin=0, vmax=1)
            cmp_fig.tight_layout()
            cmp_fig.savefig(
                os.path.join(RESULTS_DIR, "smoothgrad_vs_gradient.png"), dpi=150)
            plt.close(cmp_fig)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "smoothgrad.png"), dpi=150)
    plt.close(fig)
    with open(os.path.join(RESULTS_DIR, "smoothgrad.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
