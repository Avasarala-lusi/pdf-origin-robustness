"""Train on clean images, test on damaged ones, and repeat over several splits.

    python experiment.py             # five splits
    python experiment.py --splits 1  # quick check
"""
import argparse
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.contingency_tables import mcnemar

from data import CLASSES, load

HERE = Path(__file__).parent


def models(seed):
    """Scaling sits inside each pipeline, so it only ever learns from training images."""
    forest = GridSearchCV(
        make_pipeline(StandardScaler(), RandomForestClassifier(random_state=seed)),
        {"randomforestclassifier__n_estimators": [100, 200, 300], "randomforestclassifier__max_depth": [None, 20],
         "randomforestclassifier__max_features": ["sqrt", "log2"]}, cv=3, n_jobs=-1)
    network = RandomizedSearchCV(
        make_pipeline(StandardScaler(), MLPClassifier(max_iter=200, early_stopping=True, random_state=seed)),
        {"mlpclassifier__hidden_layer_sizes": [(256, 128), (512, 256), (512, 256, 128), (256, 128, 64)],
         "mlpclassifier__alpha": [1e-5, 1e-4, 1e-3], "mlpclassifier__learning_rate_init": [0.001, 0.01],
         "mlpclassifier__batch_size": [32, 64, 128]}, n_iter=12, cv=3, random_state=seed, n_jobs=-1)
    return {
        "SVM": make_pipeline(StandardScaler(), SVC(C=10.0)),
        "Linear (SGD)": make_pipeline(StandardScaler(), SGDClassifier(loss="modified_huber", alpha=0.001, random_state=seed)),
        "Random forest": forest,
        "Neural network": network,
    }


def compare(right):
    """Exact McNemar test for each pair: do two models get different images wrong?"""
    rows = []
    for a, b in combinations(right, 2):
        only_a, only_b = int((right[a] & ~right[b]).sum()), int((~right[a] & right[b]).sum())
        p = mcnemar([[0, only_a], [only_b, 0]], exact=True).pvalue if only_a + only_b else 1.0
        rows.append({"model_a": a, "model_b": b, "only_a_right": only_a, "only_b_right": only_b, "p_value": round(float(p), 4)})
    return pd.DataFrame(rows)


def plot(summary):
    mean = summary["accuracy_mean"].unstack("condition")
    spread = summary["accuracy_sd"].unstack("condition")
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    image = ax.imshow(mean, vmin=0.4, vmax=1, cmap="Blues", aspect="auto")
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            value = mean.iat[i, j]
            ax.text(j, i, f"{value:.0%}\n± {100 * spread.iat[i, j]:.0f}", ha="center", va="center",
                    color="white" if value > 0.75 else "#1b2a41", fontsize=10)
    ax.set_xticks(range(mean.shape[1]), mean.columns)
    ax.set_yticks(range(mean.shape[0]), mean.index)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Accuracy on test images, by type of damage (mean ± SD over splits)", loc="left", fontsize=11)
    fig.colorbar(image, format=lambda v, _: f"{v:.0%}")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "robustness.png", dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    features, y, sizes = load()
    print(f"{len(y)} images: " + ", ".join(f"{(y == i).sum()} {name}" for i, name in enumerate(CLASSES)))
    rows, confusions = [], []
    for split in range(args.splits):
        seed = 42 + split
        train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
        tree = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(sizes[train], y[train])
        rows.append({"split": split, "model": "Image size only", "condition": "Clean",
                     "accuracy": accuracy_score(y[test], tree.predict(sizes[test])),
                     "macro_f1": f1_score(y[test], tree.predict(sizes[test]), average="macro")})
        right = {}
        for name, model in models(seed).items():
            model.fit(features["Clean"][train], y[train])
            for condition, X in features.items():
                predicted = model.predict(X[test])
                rows.append({"split": split, "model": name, "condition": condition,
                             "accuracy": accuracy_score(y[test], predicted),
                             "macro_f1": f1_score(y[test], predicted, average="macro")})
                for i, counts in enumerate(confusion_matrix(y[test], predicted, labels=range(len(CLASSES)))):
                    confusions.append({"split": split, "model": name, "condition": condition, "actual": CLASSES[i],
                                       **dict(zip(CLASSES, counts))})
                if condition == "Clean":
                    right[name] = predicted == y[test]
            print(f"split {split + 1}: {name} done", flush=True)
        if split == 0:
            compare(right).to_csv(HERE / "results" / "mcnemar_first_split.csv", index=False)
    results = pd.DataFrame(rows)
    results.round(4).to_csv(HERE / "results" / "all_splits.csv", index=False)
    pd.DataFrame(confusions).groupby(["model", "condition", "actual"], sort=False)[CLASSES].sum().to_csv(HERE / "results" / "confusion_counts.csv")
    summary = results.groupby(["model", "condition"], sort=False).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", lambda v: v.std(ddof=0)),
        accuracy_min=("accuracy", "min"), macro_f1_mean=("macro_f1", "mean"))
    summary.round(4).to_csv(HERE / "results" / "summary.csv")
    print(summary.round(3).to_string())
    plot(summary.drop("Image size only"))


if __name__ == "__main__":
    main()
