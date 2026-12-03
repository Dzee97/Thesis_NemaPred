import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import skbio
from common import parse_config
from joblib import parallel_backend
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.exceptions import ExperimentalWarning
from optuna_integration import OptunaSearchCV
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm


@dataclass
class Config:
    input_tree: Path
    input_trait_data: Path
    trait_column: str  # "all" or the name of one trait
    k_folds: int
    repeats: int
    n_trials: int  # Optuna trials per outer hold-out genus
    seed: int
    output_sweep: Path
    output_predictions: Path
    output_summary: Path
    output_plot: Path


def create_influence_matrix(
    tree: skbio.TreeNode, taxa: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    taxon_index = {name: i for i, name in enumerate(taxa)}

    edges = [node for node in tree.postorder() if node.parent is not None]
    branch_lengths = np.empty(len(edges), dtype=float)
    influence = np.zeros((len(taxa), len(edges)), dtype=float)

    for j, node in enumerate(edges):
        if node.length is None:
            raise ValueError("All tree edges must have branch lengths for PEM")
        if node.length < 0:
            raise ValueError("PEM cannot use negative branch lengths")

        branch_lengths[j] = node.length

        for tip in node.tips(include_self=True):
            i = taxon_index.get(str(tip.name))
            if i is not None:
                influence[i, j] = 1.0

    return influence, branch_lengths


class PEMTransformer(BaseEstimator, TransformerMixin):
    """Build a PEM on training taxa and project held-out taxa onto it."""

    def __init__(self, branch_lengths: np.ndarray, steepness: float = 0.0):
        self.branch_lengths = branch_lengths
        self.steepness = steepness

    def fit(self, X: np.ndarray, y=None):
        # Remove branches that only lead to held-out taxa.
        self.active_edges_ = np.any(X > 0, axis=0)
        B_train = X[:, self.active_edges_]
        phi = self.branch_lengths[self.active_edges_]

        # Standard PEM edge weighting with psi = 1.
        self.edge_weights_ = np.zeros_like(phi)
        positive = phi > 0
        self.edge_weights_[positive] = phi[positive] ** ((1.0 - self.steepness) / 2.0)

        weighted_train = B_train * self.edge_weights_
        self.column_mean_ = weighted_train.mean(axis=0)
        X_centered = weighted_train - self.column_mean_

        U, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)
        if singular_values.size == 0:
            raise ValueError("No PEM axes could be calculated from this training tree")

        # Test singular values against the largest one (numerical rank).
        tolerance = np.finfo(float).eps * max(X_centered.shape) * singular_values[0]
        keep = singular_values > tolerance
        if not np.any(keep):
            raise ValueError("Training tree has no non-zero PEM axes")

        self.projection_matrix_ = Vt[keep].T / singular_values[keep]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        B = X[:, self.active_edges_]
        weighted = B * self.edge_weights_
        X_centered = weighted - self.column_mean_
        return (X_centered @ self.projection_matrix_).astype(np.float32)


def make_pipeline(branch_lengths: np.ndarray, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("pem", PEMTransformer(branch_lengths=branch_lengths)),
            (
                "clf",
                LogisticRegression(
                    solver="saga",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


def make_distance_matrix(tree: skbio.TreeNode, taxa: np.ndarray) -> np.ndarray:
    """Patristic distances for the nearest labeled-genus baseline."""
    tips = [tree.find(str(name)) for name in taxa]
    if any(tip is None for tip in tips):
        raise ValueError("A trait genus could not be found in the tree")

    distances = np.zeros((len(taxa), len(taxa)), dtype=float)
    for i in range(len(taxa)):
        for j in range(i + 1, len(taxa)):
            distances[i, j] = distances[j, i] = tips[i].distance(tips[j])
    return distances


def loo_neg_log_loss(estimator, X: np.ndarray, y: np.ndarray) -> float:
    """Negative log loss, even when a LOO fold contains just one label.

    If a held-out label is absent from training, assign it probability zero
    before clipping; the associated large penalty is unavoidable in that fold.
    """
    probs = estimator.predict_proba(X)
    classes = estimator.named_steps["clf"].classes_
    class_index = {int(label): i for i, label in enumerate(classes)}

    true_probs = np.array(
        [
            probs[i, class_index[int(label)]] if int(label) in class_index else 0.0
            for i, label in enumerate(y)
        ],
        dtype=float,
    )
    return float(np.mean(np.log(np.clip(true_probs, 1e-15, 1.0))))


def evaluate_trait(
    trait: str,
    trait_df: pd.DataFrame,
    tree: skbio.TreeNode,
    cfg: Config,
) -> tuple[list[dict], list[dict], list[dict]]:
    print(f"\n--- Trait: {trait} ---")

    trait_series = trait_df.set_index("worms_genus")[trait].dropna()
    taxa = np.array([str(tip.name) for tip in tree.tips() if str(tip.name) in trait_series.index])
    if len(taxa) < 3:
        print(f"Skipping {trait}: too few labeled genera")
        return [], [], []

    le = LabelEncoder()
    y = np.asarray(le.fit_transform(trait_series.loc[taxa]))
    if len(le.classes_) < 2:
        print(f"Skipping {trait}: only one trait category")
        return [], [], []

    influence, branch_lengths = create_influence_matrix(tree, taxa)
    distances = make_distance_matrix(tree, taxa)

    param_distributions = {
        "pem__steepness": FloatDistribution(0.0, 0.9),
        "clf__C": FloatDistribution(1e-4, 1e4, log=True),
        "clf__l1_ratio": FloatDistribution(0.1, 0.9),
        "clf__class_weight": CategoricalDistribution([None, "balanced"]),
    }

    predictions = []
    trials = []
    loo = LeaveOneOut()
    for outer_idx, (train_idx, test_idx) in enumerate(
        tqdm(loo.split(influence), total=len(taxa), desc=trait)
    ):
        i = int(test_idx[0])
        train_y = y[train_idx]
        counts = np.bincount(train_y, minlength=len(le.classes_))
        nonzero_counts = counts[counts > 0]
        # A two-class trait with a singleton category can leave only one
        # training class. No supervised classifier can be fitted in that fold.
        if len(nonzero_counts) < 2:
            nearest_idx = min(train_idx, key=lambda j: (distances[i, j], str(taxa[j])))
            predictions.append(
                {
                    "trait": trait,
                    "genus": str(taxa[i]),
                    "true_label": str(le.classes_[y[i]]),
                    "logreg_prediction": None,
                    "nearest_prediction": str(le.classes_[y[nearest_idx]]),
                    "logreg_correct": np.nan,
                    "nearest_correct": int(y[nearest_idx] == y[i]),
                    "nearest_genus": str(taxa[nearest_idx]),
                    "nearest_distance": float(distances[i, nearest_idx]),
                    "logreg_true_probability": np.nan,
                    "logreg_log_loss": np.nan,
                    "true_class_in_training": False,
                    "n_training_genera": int(len(train_idx)),
                    "inner_folds": np.nan,
                    "inner_repeats": cfg.repeats,
                    "inner_best_macro_f1": np.nan,
                    "best_steepness": np.nan,
                    "best_C": np.nan,
                    "best_l1_ratio": np.nan,
                    "best_class_weight": "not_fitted",
                }
            )
            continue

        # Keep the requested fold count, but avoid reducing it unnecessarily
        # when every class has at least two training examples.
        min_class_count = int(nonzero_counts.min())
        folds = min(cfg.k_folds, min_class_count) if min_class_count >= 2 else cfg.k_folds
        folds = min(folds, len(train_idx))
        cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=cfg.repeats, random_state=cfg.seed)

        pipe = make_pipeline(branch_lengths, cfg.seed)
        with parallel_backend("threading"), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=ExperimentalWarning)
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            # With a singleton category, stratification is imperfect.
            # Keep all outer genera in the evaluation.
            warnings.filterwarnings(
                "ignore", message="The least populated class in y", category=UserWarning
            )
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            search = OptunaSearchCV(
                estimator=pipe,
                param_distributions=param_distributions,
                n_trials=cfg.n_trials,
                cv=cv,
                scoring=loo_neg_log_loss,
                n_jobs=-1,  # Avoid nested parallelism across 1000+ searches
                random_state=cfg.seed + outer_idx,
                refit=True,
                return_train_score=False,
                error_score="raise",
                verbose=0,
            )
            search.fit(influence[train_idx], train_y)

        best = search.best_params_
        best_pipe = search.best_estimator_
        pred_lr = int(best_pipe.predict(influence[test_idx])[0])

        # Map any missing category (e.g. held-out singleton) to probability zero.
        probs_lr = np.zeros(len(le.classes_), dtype=float)
        probs_lr[best_pipe.classes_.astype(int)] = best_pipe.predict_proba(influence[test_idx])[0]

        # Nearest reference genus by tree path length, excluding the held-out tip.
        nearest_idx = min(train_idx, key=lambda j: (distances[i, j], str(taxa[j])))
        pred_nn = int(y[nearest_idx])
        true_class_seen = bool(counts[y[i]] > 0)

        record = {
            "trait": trait,
            "genus": str(taxa[i]),
            "true_label": str(le.classes_[y[i]]),
            "logreg_prediction": str(le.classes_[pred_lr]),
            "nearest_prediction": str(le.classes_[pred_nn]),
            "logreg_correct": int(pred_lr == y[i]),
            "nearest_correct": int(pred_nn == y[i]),
            "nearest_genus": str(taxa[nearest_idx]),
            "nearest_distance": float(distances[i, nearest_idx]),
            "logreg_true_probability": float(probs_lr[y[i]]),
            "logreg_log_loss": float(-np.log(max(probs_lr[y[i]], 1e-15))),
            "true_class_in_training": true_class_seen,
            "n_training_genera": int(len(train_idx)),
            "inner_folds": int(folds),
            "inner_repeats": int(cfg.repeats),
            "inner_best_macro_f1": float(search.best_score_),
            "best_steepness": float(best["pem__steepness"]),
            "best_C": float(best["clf__C"]),
            "best_l1_ratio": float(best["clf__l1_ratio"]),
            "best_class_weight": (
                "none" if best["clf__class_weight"] is None else best["clf__class_weight"]
            ),
        }
        for label, prob in zip(le.classes_, probs_lr):
            record[f"logreg_prob_{label}"] = float(prob)
        predictions.append(record)

        # OptunaSearchCV.cv_results_ contains scores, not trial parameters.
        # Read both from the underlying Optuna trials instead.
        for trial in search.trials_:
            if trial.value is None:
                continue
            params = trial.params
            trials.append(
                {
                    "trait": trait,
                    "held_out_genus": str(taxa[i]),
                    "trial": int(trial.number),
                    "score": float(trial.value),
                    "steepness": float(params["pem__steepness"]),
                    "C": float(params["clf__C"]),
                    "l1_ratio": float(params["clf__l1_ratio"]),
                    "class_weight": (
                        "none"
                        if params["clf__class_weight"] is None
                        else params["clf__class_weight"]
                    ),
                }
            )

    results = pd.DataFrame(predictions)
    true_labels = results.true_label.to_numpy()
    valid_lr = results.logreg_prediction.notna()
    lr_true = results.loc[valid_lr, "true_label"]
    lr_pred = results.loc[valid_lr, "logreg_prediction"]
    score = {
        "trait": trait,
        "n_genera": len(taxa),
        "n_classes": len(le.classes_),
        "n_trials_per_genus": cfg.n_trials,
        "inner_repeats": cfg.repeats,
        "logreg_accuracy": accuracy_score(lr_true, lr_pred) if valid_lr.any() else np.nan,
        "n_logreg_evaluated": int(valid_lr.sum()),
        "nearest_accuracy": accuracy_score(true_labels, results.nearest_prediction),
        "logreg_macro_f1": f1_score(
            lr_true, lr_pred, labels=le.classes_, average="macro", zero_division=0
        )
        if valid_lr.any()
        else np.nan,
        "nearest_macro_f1": f1_score(
            true_labels,
            results.nearest_prediction,
            labels=le.classes_,
            average="macro",
            zero_division=0,
        ),
        "logreg_balanced_accuracy": balanced_accuracy_score(lr_true, lr_pred)
        if valid_lr.any()
        else np.nan,
        "nearest_balanced_accuracy": balanced_accuracy_score(
            true_labels, results.nearest_prediction
        ),
        "logreg_mean_log_loss": results.logreg_log_loss.mean(),
        "n_unseen_class_folds": int((~results.true_class_in_training).sum()),
        "majority_accuracy": float(np.max(np.bincount(y)) / len(y)),
    }
    print(
        f"{trait}: logistic accuracy={score['logreg_accuracy']:.3f}, "
        f"nearest accuracy={score['nearest_accuracy']:.3f}, "
        f"macro F1={score['logreg_macro_f1']:.3f}/{score['nearest_macro_f1']:.3f}"
    )
    return predictions, trials, [score]


def plot_results(summary_df: pd.DataFrame, output_plot: Path) -> None:
    if summary_df.empty:
        return

    labels = summary_df.trait.to_list()
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, len(labels) * 0.45 + 1.8)))

    for ax, metric, title in zip(axes, ("accuracy", "macro_f1"), ("LOO accuracy", "LOO macro F1")):
        ax.barh(
            positions - 0.2,
            summary_df[f"logreg_{metric}"],
            height=0.4,
            label="PEM + logistic regression",
        )
        ax.barh(
            positions + 0.2,
            summary_df[f"nearest_{metric}"],
            height=0.4,
            label="Nearest tree neighbor",
        )
        ax.set_yticks(positions, labels=labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.2)

    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_plot, dpi=200)
    plt.close(fig)


def main() -> None:
    snakemake = globals().get("snakemake", None)
    cfg = parse_config(Config, snakemake)
    if cfg.n_trials < 1 or cfg.k_folds < 2 or cfg.repeats < 1:
        raise ValueError("n_trials >= 1, k_folds >= 2 and repeats >= 1 are required")

    print("Loading tree and trait data...")
    tree: skbio.TreeNode = skbio.read(cfg.input_tree, format="newick", into=skbio.TreeNode)  # type: ignore
    trait_df = pd.read_csv(cfg.input_trait_data)
    if trait_df.worms_genus.duplicated().any():
        raise ValueError("Trait table contains duplicate genus names")

    traits = [c for c in trait_df.columns if not c.startswith("worms_")]
    if cfg.trait_column != "all":
        if cfg.trait_column not in traits:
            raise ValueError(f"Trait column not found: {cfg.trait_column}")
        traits = [cfg.trait_column]

    all_predictions, all_trials, all_summaries = [], [], []
    for trait in traits:
        predictions, trials, summaries = evaluate_trait(trait, trait_df, tree, cfg)
        all_predictions.extend(predictions)
        all_trials.extend(trials)
        all_summaries.extend(summaries)

        # Save after each trait, so completed traits survive an interrupted run.
        for path, records in (
            (cfg.output_predictions, all_predictions),
            (cfg.output_sweep, all_trials),
            (cfg.output_summary, all_summaries),
        ):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).to_csv(path, index=False)
        Path(cfg.output_plot).parent.mkdir(parents=True, exist_ok=True)
        plot_results(pd.DataFrame(all_summaries), cfg.output_plot)

    print("Done! Nested LOO results saved.")


if __name__ == "__main__":
    main()
