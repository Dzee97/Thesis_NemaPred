"""Compare PEM classifiers and nearest-neighbor trait transfer for all traits.

Each genus is one observation. Hyperparameters are tuned in inner CV,
and performance is evaluated in repeated, stratified outer CV.
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skbio
from common import parse_config
from scipy.stats import loguniform, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm


@dataclass
class Config:
    input_tree: Path
    input_trait_data: Path
    k_folds: int
    repeats: int
    inner_folds: int
    search_trials: int
    seed: int
    output_sweep: Path
    output_predictions: Path
    output_genus_comparison: Path
    output_summary: Path
    output_plot: Path


def create_influence_matrix(tree: skbio.TreeNode, taxa: np.ndarray):
    taxon_index = {name: i for i, name in enumerate(taxa)}
    edges = [node for node in tree.postorder() if node.parent is not None]
    branch_lengths = np.empty(len(edges))
    influence = np.zeros((len(taxa), len(edges)))

    for j, node in enumerate(edges):
        if node.length is None or node.length < 0:
            raise ValueError("Every tree branch needs a nonnegative length")
        branch_lengths[j] = node.length
        for tip in node.tips(include_self=True):
            i = taxon_index.get(str(tip.name))
            if i is not None:
                influence[i, j] = 1.0

    return influence, branch_lengths


class PEMTransformer(BaseEstimator, TransformerMixin):
    """Construct the PEM from training genera and project test genera."""

    def __init__(self, branch_lengths: np.ndarray, steepness: float = 0.5):
        self.branch_lengths = branch_lengths
        self.steepness = steepness

    def fit(self, X: np.ndarray, y=None):
        self.active_edges_ = np.any(X > 0, axis=0)
        lengths = self.branch_lengths[self.active_edges_]
        self.edge_weights_ = np.zeros_like(lengths)
        positive = lengths > 0
        self.edge_weights_[positive] = lengths[positive] ** ((1 - self.steepness) / 2)

        weighted = X[:, self.active_edges_] * self.edge_weights_
        self.column_mean_ = weighted.mean(axis=0)
        centered = weighted - self.column_mean_

        _, singular_values, Vt = np.linalg.svd(centered, full_matrices=False)
        tol = np.finfo(float).eps * max(centered.shape) * singular_values.max()
        keep = singular_values > tol
        if not keep.any():
            raise ValueError("No nonzero PEM axes")
        self.projection_matrix_ = Vt[keep].T / singular_values[keep]
        return self

    def transform(self, X: np.ndarray):
        weighted = X[:, self.active_edges_] * self.edge_weights_
        return ((weighted - self.column_mean_) @ self.projection_matrix_).astype(np.float32)


def patristic_distances(influence: np.ndarray, branch_lengths: np.ndarray):
    """Pairwise tree distances: length of branches belonging to only one tip."""
    root_distance = influence @ branch_lengths
    shared = (influence * branch_lengths) @ influence.T
    return np.maximum(root_distance[:, None] + root_distance[None, :] - 2 * shared, 0)


def aligned_probabilities(estimator, X: np.ndarray, n_classes: int):
    """Handle rare classes missing from a particular training fold."""
    probabilities = np.zeros((len(X), n_classes))
    probabilities[:, estimator.classes_.astype(int)] = estimator.predict_proba(X)
    return probabilities


def log_loss_score(estimator, X: np.ndarray, y: np.ndarray):
    """Negative log loss, also when a rare class was absent during fitting."""
    probabilities = aligned_probabilities(estimator, X, n_classes=log_loss_score.n_classes)
    true_probabilities = probabilities[np.arange(len(y)), y]
    return float(np.log(np.clip(true_probabilities, 1e-12, 1)).mean())


# This attribute is updated once per trait, before fitting either classifier.
log_loss_score.n_classes = 0


def make_models(branch_lengths: np.ndarray, seed: int):
    lr = Pipeline(
        [
            ("pem", PEMTransformer(branch_lengths)),
            (
                "clf",
                LogisticRegression(
                    solver="saga",
                    penalty="elasticnet",
                    max_iter=3000,
                    tol=1e-3,
                    random_state=seed,
                ),
            ),
        ]
    )
    rf = Pipeline(
        [
            ("pem", PEMTransformer(branch_lengths)),
            ("clf", RandomForestClassifier(n_estimators=150, n_jobs=1, random_state=seed)),
        ]
    )

    searches = {
        "logistic_regression": (
            lr,
            {
                "pem__steepness": uniform(0, 0.9),
                "clf__C": loguniform(1e-3, 1e3),
                "clf__l1_ratio": uniform(0, 1),
            },
        ),
        "random_forest": (
            rf,
            {
                "pem__steepness": uniform(0, 0.9),
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", 0.5, 1.0],
                "clf__max_depth": [None, 3, 5, 10],
            },
        ),
    }
    return searches


def make_inner_splits(y: np.ndarray, n_folds: int, seed: int):
    n_folds = min(n_folds, len(y))
    class_counts = np.bincount(y)
    class_counts = class_counts[class_counts > 0]
    if class_counts.min() >= n_folds:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    else:
        # For rare categories there may be no valid stratified inner split.
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(cv.split(np.zeros(len(y)), y))
    return [(tr, te) for tr, te in splits if len(np.unique(y[tr])) >= 2]


def add_predictions(records, trait, model, taxa, truth, predicted, probabilities, le, repeat, fold):
    for i, taxon in enumerate(taxa):
        record = {
            "trait": trait,
            "genus": taxon,
            "model": model,
            "repeat": repeat,
            "fold": fold,
            "true_label": str(le.classes_[truth[i]]),
            "predicted_label": str(le.classes_[predicted[i]]),
            "correct": int(truth[i] == predicted[i]),
            "true_probability": np.nan,
            "probabilities": "",
        }
        if probabilities is not None:
            record["true_probability"] = float(probabilities[i, truth[i]])
            record["probabilities"] = json.dumps(
                {str(label): round(float(p), 6) for label, p in zip(le.classes_, probabilities[i])}
            )
        records.append(record)


def summarize_genera(predictions: pd.DataFrame):
    rows = []
    for (trait, genus, model), group in predictions.groupby(["trait", "genus", "model"]):
        rows.append(
            {
                "trait": trait,
                "genus": genus,
                "model": model,
                "true_label": group.true_label.iloc[0],
                "most_common_prediction": group.predicted_label.value_counts().idxmax(),
                "correct_fraction": group.correct.mean(),
                "mean_true_probability": group.true_probability.mean(),
            }
        )
    comparison = pd.DataFrame(rows).pivot(
        index=["trait", "genus", "true_label"],
        columns="model",
        values=["most_common_prediction", "correct_fraction", "mean_true_probability"],
    )
    comparison.columns = [f"{model}_{field}" for field, model in comparison.columns]
    return comparison.reset_index().sort_values(["trait", "genus"])


def plot_results(summary: pd.DataFrame, output: Path):
    metrics = ["accuracy", "macro_f1", "log_loss"]
    titles = ["Accuracy", "Macro F1", "Cross-entropy (lower is better)"]
    models = ["logistic_regression", "random_forest", "nearest_neighbor"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    for ax, metric, title in zip(axes, metrics, titles):
        values = summary.pivot(index="trait", columns="model", values=metric)
        x = np.arange(len(values))
        width = 0.25
        for i, model in enumerate(models):
            if model in values:
                ax.bar(x + (i - 1) * width, values[model], width, label=model)
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.2)
        if metric == "accuracy":
            ax.legend(ncol=3, fontsize=9)
        ax.set_xticks(x, values.index, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    cfg = parse_config(Config, globals().get("snakemake", None))
    tree = skbio.read(cfg.input_tree, format="newick", into=skbio.TreeNode)
    trait_df = pd.read_csv(cfg.input_trait_data).set_index("worms_genus")
    if not trait_df.index.is_unique:
        raise ValueError("Trait table must contain one row per genus")

    trait_columns = [c for c in trait_df if c not in {"worms_class", "worms_order", "worms_family"}]
    tree_taxa = [str(tip.name) for tip in tree.tips()]

    predictions = []
    tuning = []
    summary_rows = []

    for trait in trait_columns:
        taxa = np.array(
            [
                name
                for name in tree_taxa
                if name in trait_df.index and pd.notna(trait_df.loc[name, trait])
            ]
        )
        le = LabelEncoder()
        y = le.fit_transform(trait_df.loc[taxa, trait])
        n_classes = len(le.classes_)
        if n_classes < 2:
            print(f"Skipping {trait}: fewer than two classes")
            continue

        print(f"\n{trait}: {len(taxa)} genera, {n_classes} classes")
        influence, lengths = create_influence_matrix(tree, taxa)
        distances = patristic_distances(influence, lengths)
        outer_cv = RepeatedStratifiedKFold(
            n_splits=cfg.k_folds, n_repeats=cfg.repeats, random_state=cfg.seed
        )
        log_loss_score.n_classes = n_classes
        prior_losses = []

        for split_idx, (train, test) in enumerate(
            tqdm(
                outer_cv.split(influence, y),
                total=cfg.k_folds * cfg.repeats,
                desc=trait,
                leave=False,
            )
        ):
            repeat, fold = divmod(split_idx, cfg.k_folds)
            X_train, X_test = influence[train], influence[test]
            y_train, y_test = y[train], y[test]
            inner_splits = (
                make_inner_splits(y_train, cfg.inner_folds, cfg.seed + split_idx)
                if len(np.unique(y_train)) >= 2
                else []
            )

            # Uninformed baseline for comparing the probabilistic classifiers.
            counts = np.bincount(y_train, minlength=n_classes)
            prior = (counts + 0.5) / (len(train) + 0.5 * n_classes)
            prior_losses.extend(-np.log(prior[y_test]))

            # Nearest labeled genus by patristic tree distance.
            neighbors = train[np.argmin(distances[np.ix_(test, train)], axis=1)]
            add_predictions(
                predictions,
                trait,
                "nearest_neighbor",
                taxa[test],
                y_test,
                y[neighbors],
                None,
                le,
                repeat,
                fold,
            )

            for model, (pipeline, parameters) in make_models(lengths, cfg.seed).items():
                if not inner_splits:
                    # No valid inner CV is possible for extremely rare traits.
                    # Predict the training-set majority class rather than crash.
                    best = DummyClassifier(strategy="prior").fit(X_train, y_train)
                    probabilities = aligned_probabilities(best, X_test, n_classes)
                    predicted = probabilities.argmax(axis=1)
                    add_predictions(
                        predictions,
                        trait,
                        model,
                        taxa[test],
                        y_test,
                        predicted,
                        probabilities,
                        le,
                        repeat,
                        fold,
                    )
                    continue

                search = RandomizedSearchCV(
                    pipeline,
                    parameters,
                    n_iter=cfg.search_trials,
                    scoring=log_loss_score,
                    cv=inner_splits,
                    random_state=cfg.seed + split_idx,
                    n_jobs=1,
                    refit=False,
                    error_score="raise",
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    search.fit(X_train, y_train)
                    best = clone(pipeline).set_params(**search.best_params_)
                    best.fit(X_train, y_train)

                probabilities = aligned_probabilities(best, X_test, n_classes)
                predicted = probabilities.argmax(axis=1)
                add_predictions(
                    predictions,
                    trait,
                    model,
                    taxa[test],
                    y_test,
                    predicted,
                    probabilities,
                    le,
                    repeat,
                    fold,
                )

                trial_df = pd.DataFrame(search.cv_results_)[
                    ["params", "mean_test_score", "rank_test_score"]
                ].copy()
                for _, row in trial_df.iterrows():
                    tuning.append(
                        {
                            "trait": trait,
                            "model": model,
                            "repeat": repeat,
                            "fold": fold,
                            "parameters": json.dumps(row["params"]),
                            "inner_log_loss": -row["mean_test_score"],
                            "rank": row["rank_test_score"],
                        }
                    )

        trait_predictions = pd.DataFrame([r for r in predictions if r["trait"] == trait])
        for model, group in trait_predictions.groupby("model"):
            log_loss = np.nan
            if model != "nearest_neighbor":
                log_loss = -np.log(
                    np.clip(group.true_probability.to_numpy(dtype=float), 1e-12, 1)
                ).mean()
            summary_rows.append(
                {
                    "trait": trait,
                    "model": model,
                    "n_genera": len(taxa),
                    "n_classes": n_classes,
                    "min_class_count": np.bincount(y).min(),
                    "accuracy": accuracy_score(group.true_label, group.predicted_label),
                    "macro_f1": f1_score(group.true_label, group.predicted_label, average="macro"),
                    "log_loss": log_loss,
                    "prior_log_loss": np.mean(prior_losses),
                    "log_loss_skill": 1 - log_loss / np.mean(prior_losses)
                    if np.isfinite(log_loss)
                    else np.nan,
                }
            )

    predictions_df = pd.DataFrame(predictions)
    summary_df = pd.DataFrame(summary_rows)
    genus_df = summarize_genera(predictions_df)

    for output in (
        cfg.output_sweep,
        cfg.output_predictions,
        cfg.output_genus_comparison,
        cfg.output_summary,
        cfg.output_plot,
    ):
        Path(output).parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(tuning).to_csv(cfg.output_sweep, index=False)
    predictions_df.to_csv(cfg.output_predictions, index=False)
    genus_df.to_csv(cfg.output_genus_comparison, index=False)
    summary_df.to_csv(cfg.output_summary, index=False)
    plot_results(summary_df, cfg.output_plot)
    print("\nFinished. Results saved to:", cfg.output_summary)


if __name__ == "__main__":
    main()
