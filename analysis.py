# Compare LIME and SmoothGrad on the same superpixels.
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.stats import kendalltau, spearmanr
from skimage.segmentation import mark_boundaries
from torchvision.transforms import functional as TF

import lime
import smoothgrad as sg
from common import (DEVICE, RESULTS_DIR, SAMPLES_DIR, load_labels, load_model,
                    load_samples, normalize)


def pool(saliency, segments, reduce):
    """Apply reduce to the pixel scores inside each superpixel."""
    return np.array([reduce(saliency[segments == j])
                     for j in range(segments.max() + 1)])


def correlations(a, b):
    tau, spearman = kendalltau(a, b), spearmanr(a, b)
    return {"kendall": float(tau.statistic), "kendall_p": float(tau.pvalue),
            "spearman": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue)}


def uncropped(model, labels, name):
    """Prediction when the whole image is resized to 224x224 without cropping.

    Used in (c)(i) to test whether the center crop causes an error. The true
    class is taken from the file name.
    """
    image = Image.open(os.path.join(SAMPLES_DIR, name)).convert("RGB")
    x = normalize(TF.to_tensor(TF.resize(image, [224, 224]))).to(DEVICE)
    with torch.no_grad():
        probs = model(x[None]).softmax(dim=1)[0]
    true = labels.index(os.path.splitext(name)[0])
    return {"predicted": labels[int(probs.argmax())],
            "probability": float(probs.max()),
            "true_class_rank": int((probs > probs[true]).sum()) + 1}


def main():
    model = load_model()
    labels = load_labels()
    samples = load_samples()

    fig, rows = plt.subplots(len(samples), 3, figsize=(10.5, 3.3 * len(samples)))
    report = []
    for axes, (name, image) in zip(rows, samples):
        x = normalize(image).to(DEVICE)
        with torch.no_grad():
            probs = model(x[None]).softmax(dim=1)[0]
        target = int(probs.argmax())

        # Same superpixels, seeds and settings as in parts (a) and (b).
        segments = lime.segment(image)
        coef, _ = lime.explain(model, image, segments, target, lime.SEEDS[0])
        pixels = sg.saliency(sg.smoothgrad(model, x, target, sg.SEED))
        summed = pool(pixels, segments, np.sum)
        averaged = pool(pixels, segments, np.mean)
        sizes = pool(pixels, segments, np.size)

        top_lime = np.argsort(coef)[::-1][:lime.TOP_K]
        top_lime_abs = np.argsort(np.abs(coef))[::-1][:lime.TOP_K]
        top_sg = np.argsort(summed)[::-1][:lime.TOP_K]

        entry = {
            "image": name,
            "predicted": labels[target],
            "probability": float(probs[target]),
            "superpixels": int(segments.max() + 1),
            # main comparison: importance regardless of sign, whole superpixel
            "abs_lime_vs_sum": correlations(np.abs(coef), summed),
            # variants, to show how much the choices matter
            "signed_lime_vs_sum": correlations(coef, summed),
            "abs_lime_vs_mean": correlations(np.abs(coef), averaged),
            "signed_lime_vs_mean": correlations(coef, averaged),
            "size_vs_sum_spearman": float(spearmanr(sizes, summed).statistic),
            "size_vs_abs_lime_spearman":
                float(spearmanr(sizes, np.abs(coef)).statistic),
            "top5_shared_with_lime_positive":
                len(set(top_lime.tolist()) & set(top_sg.tolist())),
            "top5_shared_with_lime_abs":
                len(set(top_lime_abs.tolist()) & set(top_sg.tolist())),
            "prob_without_lime_top5": lime.deletion_check(
                model, image, segments, target, top_lime)[0],
            "prob_without_smoothgrad_top5": lime.deletion_check(
                model, image, segments, target, top_sg)[0],
        }
        entry["uncropped"] = uncropped(model, labels, name)
        report.append(entry)
        print(json.dumps(entry))

        rgb = image.permute(1, 2, 0).numpy()
        axes[0].imshow(mark_boundaries(rgb, segments))
        axes[0].set_title(f"{labels[target]}", fontsize=10)
        for ax, values, title in [(axes[1], np.abs(coef), "LIME |weight|"),
                                  (axes[2], summed, "SmoothGrad, summed")]:
            ax.imshow(values[segments], cmap="viridis", vmin=0)
            ax.set_title(title, fontsize=10)
        for ax in axes:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "comparison.png"), dpi=150)
    plt.close(fig)
    with open(os.path.join(RESULTS_DIR, "comparison.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
