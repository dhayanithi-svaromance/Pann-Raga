"""Reproducible evaluation benchmark for Pann-Raga on a labeled Pann dataset.

Runs Leave-One-Song-Out (LOSO) prototype classification (Top-1, Top-3, Macro-F1),
within-Pann vs. cross-Pann similarity margin analysis, and unsupervised
agglomerative clustering (ARI + Silhouette). Saves summary JSON and plots.

Usage:
    python eval_benchmark.py --dataset Pann_Pilot_dataset/FINAL_10
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score, confusion_matrix, f1_score

import pann_engine as pe
from pann_engine import cluster as pe_cluster
from pann_engine import config as C
from pann_engine.fingerprint import aggregate_fingerprints
from pann_engine.similarity import pann_similarity


def load_dataset_fps(dataset_dir, backend="parselmouth", use_cache=True):
    """Extract or load cached fingerprints grouped by Pann folder."""
    class_fps = {}
    for name in sorted(os.listdir(dataset_dir)):
        sub = os.path.join(dataset_dir, name)
        if not os.path.isdir(sub):
            continue
        files = pe.scan_audio_files(sub)
        if not files:
            continue
        fps = []
        for f in files:
            fp = pe.extract_song(f, backend=backend, use_cache=use_cache)
            if fp is not None:
                fps.append((os.path.basename(f), fp))
        if fps:
            class_fps[name] = fps
    return class_fps


def evaluate_loso(class_fps):
    """Leave-One-Song-Out nearest-prototype evaluation across all classes."""
    classes = sorted(class_fps.keys())
    y_true, y_pred, top3_hits = [], [], []
    within_scores, cross_scores = [], []

    for cls in classes:
        items = class_fps[cls]
        for idx, (_fname, test_fp) in enumerate(items):
            prototypes = {}
            for c in classes:
                train_fps = [
                    fp for j, (_, fp) in enumerate(class_fps[c])
                    if not (c == cls and j == idx)
                ]
                if train_fps:
                    prototypes[c] = aggregate_fingerprints(train_fps)

            ranked = pe.rank_unknown(test_fp, prototypes)
            pred_names = [name for name, _ in ranked]
            y_true.append(cls)
            y_pred.append(pred_names[0])
            top3_hits.append(cls in pred_names[:3])

            for name, sc in ranked:
                if name == cls:
                    within_scores.append(sc["final"])
                else:
                    cross_scores.append(sc["final"])

    top1 = float(np.mean([yt == yp for yt, yp in zip(y_true, y_pred)]))
    top3 = float(np.mean(top3_hits))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    # Unsupervised clustering alignment
    flat_fps, flat_labels = [], []
    for ci, cls in enumerate(classes):
        for _, fp in class_fps[cls]:
            flat_fps.append(fp)
            flat_labels.append(ci)
    cl = pe_cluster.cluster_songs(flat_fps, n_clusters=len(classes))
    ari = float(adjusted_rand_score(flat_labels, cl["labels"]))

    return {
        "feature_version": C.FEATURE_VERSION,
        "n_classes": len(classes),
        "n_songs": len(y_true),
        "classes": classes,
        "loso_top1_acc": round(top1, 4),
        "loso_top3_acc": round(top3, 4),
        "loso_macro_f1": round(macro_f1, 4),
        "mean_within_sim": round(float(np.mean(within_scores)), 4),
        "mean_cross_sim": round(float(np.mean(cross_scores)), 4),
        "sim_margin": round(float(np.mean(within_scores) - np.mean(cross_scores)), 4),
        "cluster_ari": round(ari, 4),
        "cluster_silhouette": round(float(cl["silhouette"]), 4),
        "confusion_matrix": cm.tolist(),
        "within_scores": within_scores,
        "cross_scores": cross_scores,
    }


def save_plots(res, out_path):
    """Save confusion matrix + within-vs-cross similarity distribution figure."""
    classes = res["classes"]
    cm = np.array(res["confusion_matrix"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks(range(len(classes)))
    ax1.set_yticks(range(len(classes)))
    ax1.set_xticklabels(classes, rotation=40, ha="right", fontsize=8)
    ax1.set_yticklabels(classes, fontsize=8)
    ax1.set_xlabel("Predicted Pann")
    ax1.set_ylabel("True Pann")
    ax1.set_title(
        f"LOSO Confusion Matrix ({res['feature_version']})\n"
        f"Top-1: {res['loso_top1_acc']:.1%} | Top-3: {res['loso_top3_acc']:.1%} | Macro-F1: {res['loso_macro_f1']:.3f}",
        fontsize=10,
    )
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            if val > 0:
                ax1.text(j, i, str(val), ha="center", va="center",
                         color="white" if val > cm.max() * 0.55 else "black", fontsize=8)

    bins = np.linspace(
        min(min(res["cross_scores"]), min(res["within_scores"])) - 0.02,
        max(max(res["cross_scores"]), max(res["within_scores"])) + 0.02,
        24,
    )
    ax2.hist(res["cross_scores"], bins=bins, alpha=0.65, density=True, label=f"Cross-Pann (μ={res['mean_cross_sim']:.3f})")
    ax2.hist(res["within_scores"], bins=bins, alpha=0.65, density=True, label=f"Same-Pann (μ={res['mean_within_sim']:.3f})")
    ax2.set_xlabel("Final Similarity Score")
    ax2.set_ylabel("Density")
    ax2.set_title(
        f"Similarity Separation (Margin Δ={res['sim_margin']:+.3f})\n"
        f"Cluster ARI: {res['cluster_ari']:.3f} | Silhouette: {res['cluster_silhouette']:.3f}",
        fontsize=10,
    )
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Pann-Raga LOSO & clustering")
    parser.add_argument("--dataset", default="Pann_Pilot_dataset/FINAL_10")
    parser.add_argument("--backend", default="parselmouth", choices=["parselmouth", "crepe"])
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    class_fps = load_dataset_fps(args.dataset, backend=args.backend, use_cache=not args.no_cache)
    res = evaluate_loso(class_fps)

    summary = {k: v for k, v in res.items() if k not in ("within_scores", "cross_scores")}
    print(json.dumps(summary, indent=2))

    tag = C.FEATURE_VERSION.replace(".", "_")
    with open(os.path.join(args.out_dir, f"benchmark_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    save_plots(res, os.path.join(args.out_dir, f"benchmark_{tag}.png"))


if __name__ == "__main__":
    main()
