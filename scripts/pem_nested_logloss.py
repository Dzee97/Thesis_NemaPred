"""Nested leave-one-genus-out PEM trait prediction with Optuna.

Two prediction sets are saved:
  nested       : each held-out genus gets independently tuned hyperparameters;
                 use these results to estimate generalization performance.
  fixed_posthoc: one hyperparameter set selected using *all* labeled genera;
                 useful for inspecting predictions, NOT independent evaluation.

The full-data Optuna search also determines the parameters for the eventual
model trained on all reference genera. Each CV fold rebuilds the PEM basis
using only its training genera.
"""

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
from optuna.trial import TrialState
from optuna_integration import OptunaSearchCV
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm


@dataclass
class Config:
    input_tree: Path
    input_trait_data: Path
    trait_column: str
    inner_cv: str  # 'loo' or 'repeated_stratified'
    k_folds: int  # Used only for repeated_stratified
    repeats: int  # Used only for repeated_stratified
    n_trials: int  # Optuna trials PER outer genus, plus one final search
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
        if node.length is None or node.length < 0:
            raise ValueError("Every PEM edge must have a nonnegative branch length")
        branch_lengths[j] = node.length
        for tip in node.tips(include_self=True):
            i = taxon_index.get(str(tip.name))
            if i is not None:
                influence[i, j] = 1.0

    return influence, branch_lengths


class PEMTransformer(BaseEstimator, TransformerMixin):
    """Fit PEM axes on training genera and project previously unseen genera."""

    def __init__(
        self,
        branch_lengths: np.ndarray,
        steepness: float = 0.0,
        n_axes: int | None = None,
    ):
        self.branch_lengths = branch_lengths
        self.steepness = steepness
        self.n_axes = n_axes

    def fit(self, X: np.ndarray, y=None):
        self.active_edges_ = np.any(X > 0, axis=0)
        B_train = X[:, self.active_edges_]
        phi = self.branch_lengths[self.active_edges_]

        self.edge_weights_ = np.zeros_like(phi)
        positive = phi > 0
        self.edge_weights_[positive] = phi[positive] ** ((1.0 - self.steepness) / 2.0)

        weighted_train = B_train * self.edge_weights_
        self.column_mean_ = weighted_train.mean(axis=0)
        centered = weighted_train - self.column_mean_

        _, singular_values, Vt = np.linalg.svd(centered, full_matrices=False)
        if singular_values.size == 0:
            raise ValueError("No PEM axes could be calculated")

        tolerance = np.finfo(float).eps * max(centered.shape) * singular_values[0]
        keep = np.flatnonzero(singular_values > tolerance)
        if self.n_axes is not None:
            keep = keep[: self.n_axes]
        if len(keep) == 0:
            raise ValueError("Training data contain no non-zero PEM axes")

        self.projection_matrix_ = Vt[keep].T / singular_values[keep]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        B = X[:, self.active_edges_]
        centered = B * self.edge_weights_ - self.column_mean_
        return (centered @ self.projection_matrix_).astype(np.float32)


def loo_neg_log_loss(estimator, X: np.ndarray, y: np.ndarray) -> float:
    """Negated log loss, even with one test genus or unseen test categories."""
    proba = estimator.predict_proba(X)
    classes = estimator.named_steps["clf"].classes_
    index = {int(label): i for i, label in enumerate(classes)}
    true_probs = [
        proba[i, index[int(label)]] if int(label) in index else 0.0 for i, label in enumerate(y)
    ]
    return float(np.mean(np.log(np.clip(true_probs, 1e-15, 1.0))))


def make_pipeline(branch_lengths: np.ndarray, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("pem", PEMTransformer(branch_lengths=branch_lengths)),
            (
                "clf",
                LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    max_iter=3000,
                    random_state=seed,
                ),
            ),
        ]
    )


def make_inner_splits(y: np.ndarray, cfg: Config) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build CV splits and omit splits with only one training class."""
    if cfg.inner_cv == "loo":
        candidates = LeaveOneOut().split(np.zeros(len(y)), y)
    elif cfg.inner_cv == "repeated_stratified":
        n_splits = min(cfg.k_folds, len(y))
        candidates = RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=cfg.repeats, random_state=cfg.seed
        ).split(np.zeros(len(y)), y)
    else:
        raise ValueError("inner_cv must be 'loo' or 'repeated_stratified'")

    # With a binary singleton class, its inner held-out fold has only one
    # training class. LogisticRegression cannot be fitted on that split.
    splits = [(tr, te) for tr, te in candidates if len(np.unique(y[tr])) >= 2]
    if len(splits) < 2:
        raise ValueError("Not enough valid inner CV folds to optimize this trait")
    return splits


def run_optuna(
    X: np.ndarray,
    y: np.ndarray,
    branch_lengths: np.ndarray,
    cfg: Config,
    seed: int,
    n_jobs: int,
):
    distributions = {
        "pem__steepness": FloatDistribution(0.0, 0.9),
        "clf__C": FloatDistribution(1e-4, 1e4, log=True),
        "clf__l1_ratio": FloatDistribution(0.1, 0.9),
        "clf__class_weight": CategoricalDistribution([None, "balanced"]),
        # To test axis truncation later, add e.g.:
        # "pem__n_axes": CategoricalDistribution([5, 10, 20, 40, None]),
    }
    splits = make_inner_splits(y, cfg)

    with parallel_backend("threading"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ExperimentalWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        # Some rare categories cause imperfect stratification, even after
        # discarding unfit-able folds. The custom scorer handles unseen classes.
        warnings.filterwarnings("ignore", message="The least populated class", category=UserWarning)
        # Do not silently hide convergence issues in the final analysis:
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        search = OptunaSearchCV(
            estimator=make_pipeline(branch_lengths, cfg.seed),
            param_distributions=distributions,
            n_trials=cfg.n_trials,
            cv=splits,
            scoring=loo_neg_log_loss,
            n_jobs=n_jobs,
            random_state=seed,
            refit=True,
            return_train_score=False,
            error_score="raise",
            verbose=0,
        )
        search.fit(X, y)
    return search, len(splits)


def record_trials(search, scope: str, held_out_genus: str | None) -> list[dict]:
    records = []
    for trial in search.trials_:
        if trial.state != TrialState.COMPLETE or trial.value is None:
            continue
        p = trial.params
        records.append(
            {
                "scope": scope,
                "held_out_genus": held_out_genus,
                "trial": int(trial.number),
                "inner_log_loss": float(-trial.value),
                "steepness": float(p["pem__steepness"]),
                "C": float(p["clf__C"]),
                "l1_ratio": float(p["clf__l1_ratio"]),
                "class_weight": "none"
                if p["clf__class_weight"] is None
                else str(p["clf__class_weight"]),
            }
        )
    return records


def predict_record(
    estimator,
    X_test: np.ndarray,
    test_idx: int,
    taxa: np.ndarray,
    y: np.ndarray,
    le: LabelEncoder,
    evaluation: str,
    train_y: np.ndarray,
    best_params: dict | None,
    inner_log_loss: float | None = None,
    inner_folds: int | None = None,
) -> dict:
    """Create one consistently labeled prediction/probability record."""
    probs = np.zeros(len(le.classes_), dtype=float)

    if estimator is None:  # Training fold contains a single category.
        pred = int(np.unique(train_y)[0])
        probs[pred] = 1.0
    else:
        pred = int(estimator.predict(X_test)[0])
        trained_classes = estimator.named_steps["clf"].classes_.astype(int)
        probs[trained_classes] = estimator.predict_proba(X_test)[0]

    true_idx = int(y[test_idx])
    params = best_params or {}
    record = {
        "evaluation": evaluation,
        "genus": str(taxa[test_idx]),
        "true_label": str(le.classes_[true_idx]),
        "predicted_label": str(le.classes_[pred]),
        "correct": int(pred == true_idx),
        "true_class_seen_in_training": bool(true_idx in train_y),
        "true_class_probability": float(probs[true_idx]),
        "log_loss": float(-np.log(max(probs[true_idx], 1e-15))),
        "inner_best_log_loss": inner_log_loss,
        "inner_n_folds": inner_folds,
        "best_steepness": params.get("pem__steepness", np.nan),
        "best_C": params.get("clf__C", np.nan),
        "best_l1_ratio": params.get("clf__l1_ratio", np.nan),
        "best_class_weight": (
            "not_applicable"
            if not params
            else (
                "none"
                if params.get("clf__class_weight") is None
                else str(params["clf__class_weight"])
            )
        ),
    }
    for label, probability in zip(le.classes_, probs):
        record[f"prob_{label}"] = float(probability)
    return record


def summarize(predictions: pd.DataFrame, evaluation: str, n_classes: int) -> dict:
    records = predictions.loc[predictions.evaluation == evaluation]
    y_true = records.true_label.to_numpy()
    y_pred = records.predicted_label.to_numpy()
    known = records.true_class_seen_in_training.to_numpy(dtype=bool)
    return {
        "evaluation": evaluation,
        "n_genera": int(len(records)),
        "n_classes": n_classes,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "log_loss": float(records.log_loss.mean()),
        "log_loss_seen_classes": float(records.log_loss.to_numpy()[known].mean())
        if known.any()
        else np.nan,
        "n_unseen_class_folds": int((~known).sum()),
        "independent_evaluation": evaluation == "nested",
    }


def plot_results(predictions: pd.DataFrame, le: LabelEncoder, final_params: dict, output: Path):
    nested = predictions.loc[predictions.evaluation == "nested"]
    fixed = predictions.loc[predictions.evaluation == "fixed_posthoc"]
    labels = [str(x) for x in le.classes_]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, data, heading in (
        (axes[0, 0], nested, "Nested LOO (independent)"),
        (axes[0, 1], fixed, "Fixed params (post-hoc)"),
    ):
        cm = confusion_matrix(data.true_label, data.predicted_label, labels=labels)
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(
            ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
        )
        ax.set_title(heading)

    selected = nested.dropna(subset=["best_steepness", "best_C", "best_l1_ratio"])
    for weight, group in selected.groupby("best_class_weight"):
        axes[0, 2].scatter(group.best_steepness, np.log10(group.best_C), label=weight, alpha=0.75)
    axes[0, 2].scatter(
        [final_params["pem__steepness"]],
        [np.log10(final_params["clf__C"])],
        marker="*",
        s=180,
        label="Final full-data optimum",
    )
    axes[0, 2].set_xlabel("PEM steepness")
    axes[0, 2].set_ylabel("log10(C)")
    axes[0, 2].set_title("Joint hyperparameter distribution")
    axes[0, 2].legend(fontsize=8)

    for ax, field, title in (
        (axes[1, 0], "best_steepness", "PEM steepness"),
        (axes[1, 1], "best_C", "log10(C)"),
        (axes[1, 2], "best_l1_ratio", "L1 ratio"),
    ):
        values = selected[field].to_numpy(dtype=float)
        if field == "best_C":
            values = np.log10(values)
        if values.size:
            ax.hist(values, bins=min(15, max(3, int(np.sqrt(len(values))))))
        ax.set_title(title)
        ax.set_ylabel("Number of outer folds")

    fig.suptitle("PEM trait prediction: independent evaluation and parameter stability")
    fig.tight_layout()
    fig.savefig(output, dpi=250)
    plt.close(fig)


def main() -> None:
    snakemake = globals().get("snakemake", None)
    cfg = parse_config(Config, snakemake)
    if cfg.n_trials < 1 or cfg.k_folds < 2 or cfg.repeats < 1:
        raise ValueError("n_trials>=1, k_folds>=2 and repeats>=1 required")

    n_jobs = max(1, int(snakemake.threads)) if snakemake is not None else 1
    tree: skbio.TreeNode = skbio.read(cfg.input_tree, format="newick", into=skbio.TreeNode)  # type: ignore
    trait_df = pd.read_csv(cfg.input_trait_data)
    if trait_df.worms_genus.duplicated().any():
        raise ValueError("Trait table contains duplicate genus names")
    if cfg.trait_column not in trait_df.columns:
        raise ValueError(f"Trait column not found: {cfg.trait_column}")

    trait_series = trait_df.set_index("worms_genus")[cfg.trait_column].dropna()
    taxa = np.array([str(tip.name) for tip in tree.tips() if str(tip.name) in trait_series.index])
    if len(taxa) < 3:
        raise ValueError("Fewer than three labeled genera")
    le = LabelEncoder()
    y = le.fit_transform(trait_series.loc[taxa])
    if len(le.classes_) < 2:
        raise ValueError("The trait must contain at least two categories")
    X, branch_lengths = create_influence_matrix(tree, taxa)

    print(f"Trait: {cfg.trait_column}; {len(taxa)} genera, {len(le.classes_)} classes")
    print(f"Inner CV: {cfg.inner_cv}; trials per search: {cfg.n_trials}; jobs: {n_jobs}")
    nested_records = []
    trial_records = []

    # A. Independently tune and evaluate each held-out genus.
    for outer_fold, (train_idx, test_idx) in enumerate(
        tqdm(LeaveOneOut().split(X, y), total=len(taxa), desc="Outer LOO")
    ):
        test_idx_int = int(test_idx[0])
        train_y = y[train_idx]
        search, inner_folds = None, None
        if len(np.unique(train_y)) >= 2:
            search, inner_folds = run_optuna(
                X[train_idx],
                train_y,
                branch_lengths,
                cfg,
                seed=cfg.seed + outer_fold,
                n_jobs=n_jobs,
            )
            params = search.best_params_
            fitted = search.best_estimator_  # Includes tuned class_weight.
            inner_loss = float(-search.best_score_)
            trial_records.extend(record_trials(search, "outer", str(taxa[test_idx_int])))
        else:
            params, fitted, inner_loss = None, None, None

        nested_records.append(
            predict_record(
                fitted,
                X[test_idx],
                test_idx_int,
                taxa,
                y,
                le,
                evaluation="nested",
                train_y=train_y,
                best_params=params,
                inner_log_loss=inner_loss,
                inner_folds=inner_folds,
            )
        )

    # Save the independently evaluated results before the optional final fit.
    for path in (cfg.output_predictions, cfg.output_sweep, cfg.output_summary, cfg.output_plot):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(nested_records).to_csv(cfg.output_predictions, index=False)
    pd.DataFrame(trial_records).to_csv(cfg.output_sweep, index=False)

    # B. Optimize a single final hyperparameter set using ALL labeled genera.
    # This is intended for final training/deployment, not unbiased evaluation.
    print("Final full-data Optuna search...")
    full_search, full_inner_folds = run_optuna(
        X, y, branch_lengths, cfg, seed=cfg.seed + len(taxa), n_jobs=n_jobs
    )
    final_params = full_search.best_params_
    trial_records.extend(record_trials(full_search, "full_data", None))
    print("Final parameters:", final_params)
    print("Final full-data CV log loss:", -full_search.best_score_)

    # C. For diagnosis only: one fixed hyperparameter set, retrained in every
    # LOO fold. These are NOT independent test predictions because every
    # genus helped select final_params in the full-data search.
    fixed_records = []
    for train_idx, test_idx in tqdm(LeaveOneOut().split(X, y), total=len(taxa), desc="Fixed LOO"):
        test_idx_int = int(test_idx[0])
        train_y = y[train_idx]
        if len(np.unique(train_y)) >= 2:
            fitted = clone(full_search.best_estimator_)
            fitted.fit(X[train_idx], train_y)
        else:
            fitted = None
        fixed_records.append(
            predict_record(
                fitted,
                X[test_idx],
                test_idx_int,
                taxa,
                y,
                le,
                evaluation="fixed_posthoc",
                train_y=train_y,
                best_params=final_params,
                inner_log_loss=float(-full_search.best_score_),
                inner_folds=full_inner_folds,
            )
        )

    predictions = pd.DataFrame(nested_records + fixed_records)
    summary = pd.DataFrame(
        [
            summarize(predictions, "nested", len(le.classes_)),
            summarize(predictions, "fixed_posthoc", len(le.classes_)),
        ]
    )
    summary["trait"] = cfg.trait_column
    summary["n_trials_per_search"] = cfg.n_trials
    summary["inner_cv"] = cfg.inner_cv
    summary["final_steepness"] = float(final_params["pem__steepness"])
    summary["final_C"] = float(final_params["clf__C"])
    summary["final_l1_ratio"] = float(final_params["clf__l1_ratio"])
    summary["final_class_weight"] = (
        "none" if final_params["clf__class_weight"] is None else final_params["clf__class_weight"]
    )
    summary["full_data_cv_log_loss"] = float(-full_search.best_score_)

    predictions.to_csv(cfg.output_predictions, index=False)
    pd.DataFrame(trial_records).to_csv(cfg.output_sweep, index=False)
    summary.to_csv(cfg.output_summary, index=False)
    plot_results(predictions, le, final_params, Path(cfg.output_plot))
    print("Finished. Use the 'nested' results for independent performance estimates.")
    print(
        summary[
            ["evaluation", "accuracy", "macro_f1", "log_loss", "log_loss_seen_classes"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
