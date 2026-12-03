"""PEM trait prediction with nested leave-one-genus-out cross-validation.

Each outer genus and the full-data hyperparameter search run in the same
multiprocessing pool. Only 'nested' predictions are an independent evaluation;
'fixed_posthoc' predictions are diagnostic because the parameters were tuned
using all genera.
"""

import os

# Set BEFORE NumPy/sklearn imports: spawned workers inherit these limits.
# Snakemake otherwise sets them to the rule's thread count per process.
for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import multiprocessing as mp
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.exceptions import ExperimentalWarning
from optuna_integration import OptunaSearchCV
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline


@dataclass
class Config:
    input_tree: Path
    input_trait_data: Path
    trait_column: str
    n_trials: int
    seed: int
    output_sweep: Path
    output_predictions: Path
    output_summary: Path
    output_plot: Path


def create_influence_matrix(tree, taxa):
    """Rows are genera; columns indicate descendant tips of each tree branch."""
    taxon_index = {name: i for i, name in enumerate(taxa)}
    edges = [node for node in tree.postorder() if node.parent is not None]
    lengths = np.empty(len(edges))
    influence = np.zeros((len(taxa), len(edges)))

    for j, node in enumerate(edges):
        if node.length is None or node.length < 0:
            raise ValueError("Every PEM branch needs a nonnegative length")
        lengths[j] = node.length
        for tip in node.tips(include_self=True):
            i = taxon_index.get(str(tip.name))
            if i is not None:
                influence[i, j] = 1.0

    return influence, lengths


class PEMTransformer(BaseEstimator, TransformerMixin):
    """Learn phylogenetic axes on training genera; project held-out genera."""

    def __init__(self, branch_lengths, steepness=0.0, n_axes=None):
        self.branch_lengths = branch_lengths
        self.steepness = steepness
        self.n_axes = n_axes

    def fit(self, X, y=None):
        self.active_edges_ = np.any(X > 0, axis=0)
        lengths = self.branch_lengths[self.active_edges_]
        self.weights_ = np.zeros_like(lengths)
        positive = lengths > 0
        self.weights_[positive] = lengths[positive] ** ((1 - self.steepness) / 2)

        weighted = X[:, self.active_edges_] * self.weights_
        self.mean_ = weighted.mean(axis=0)
        centered = weighted - self.mean_

        _, s, Vt = np.linalg.svd(centered, full_matrices=False)
        if not len(s):
            raise ValueError("No PEM axes available")
        tolerance = np.finfo(float).eps * max(centered.shape) * s[0]
        valid = np.flatnonzero(s > tolerance)
        if self.n_axes is not None:
            valid = valid[: self.n_axes]
        if not len(valid):
            raise ValueError("No nonzero PEM axes available")
        self.projection_ = Vt[valid].T / s[valid]
        return self

    def transform(self, X):
        centered = X[:, self.active_edges_] * self.weights_ - self.mean_
        return (centered @ self.projection_).astype(np.float32)


def loo_neg_log_loss(estimator, X, y):
    """Log loss for one-sample CV folds, including classes absent from training."""
    probs = estimator.predict_proba(X)
    indices = {int(c): i for i, c in enumerate(estimator.named_steps["clf"].classes_)}
    true_probs = [probs[i, indices[int(c)]] if int(c) in indices else 0.0 for i, c in enumerate(y)]
    return float(np.mean(np.log(np.clip(true_probs, 1e-15, 1.0))))


def make_pipeline(branch_lengths, seed):
    return Pipeline(
        [
            ("pem", PEMTransformer(branch_lengths)),
            (
                "clf",
                LogisticRegression(
                    solver="saga",
                    penalty="elasticnet",
                    max_iter=3000,
                    random_state=seed,
                ),
            ),
        ]
    )


def run_optuna(X, y, branch_lengths, cfg, seed, refit=True):
    # Add/remove parameters here; CSV columns follow automatically.
    distributions = {
        "pem__steepness": FloatDistribution(0.0, 1.0),
        # "pem__n_axes": CategoricalDistribution([5, 10, 20, 40, None]),
        "clf__C": FloatDistribution(1e-3, 1e3, log=True),
        "clf__l1_ratio": FloatDistribution(0.1, 1.0),
        "clf__class_weight": CategoricalDistribution([None, "balanced"]),
    }

    # A LOO fold with just one training class cannot fit logistic regression.
    cv = [(tr, te) for tr, te in LeaveOneOut().split(X, y) if np.unique(y[tr]).size >= 2]
    if len(cv) < 2:
        raise ValueError("Not enough valid inner LOO folds for this trait")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", category=ExperimentalWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        search = OptunaSearchCV(
            estimator=make_pipeline(branch_lengths, cfg.seed),
            param_distributions=distributions,
            n_trials=cfg.n_trials,
            cv=cv,
            scoring=loo_neg_log_loss,
            n_jobs=1,  # Parallelism is across searches, not within a search.
            random_state=seed,
            refit=refit,
            return_train_score=False,
            error_score="raise",
            verbose=0,
        )
        search.fit(X, y)
    return search, len(cv)


def parameter_columns(params, prefix):
    return {
        f"{prefix}{key}": "none" if value is None else value
        for key, value in (params or {}).items()
    }


def trial_records(search, scope, genus=None):
    return [
        {
            "scope": scope,
            "held_out_genus": genus,
            "trial": trial.number,
            "state": trial.state.name,
            "inner_log_loss": -float(trial.value) if trial.value is not None else np.nan,
            **parameter_columns(trial.params, "param_"),
        }
        for trial in search.trials_
    ]


def predict_record(
    estimator,
    X_test,
    test_i,
    taxa,
    y,
    classes,
    train_y,
    evaluation,
    params=None,
    inner_loss=None,
    n_folds=None,
):
    probabilities = np.zeros(len(classes))
    if estimator is None:  # When the training data contain only one class.
        predicted = int(train_y[0])
        probabilities[predicted] = 1.0
        iterations = None
        converged = None
    else:
        clf = estimator.named_steps["clf"]
        probabilities[clf.classes_.astype(int)] = estimator.predict_proba(X_test)[0]
        predicted = int(np.argmax(probabilities))
        iterations = int(np.max(clf.n_iter_))
        converged = iterations < clf.max_iter

    truth = int(y[test_i])
    record = {
        "evaluation": evaluation,
        "genus": str(taxa[test_i]),
        "true_label": str(classes[truth]),
        "predicted_label": str(classes[predicted]),
        "correct": int(predicted == truth),
        "fit_converged": converged,
        "fit_iterations": iterations,
        "true_class_seen_in_training": bool(truth in train_y),
        "true_class_probability": float(probabilities[truth]),
        "log_loss": float(-np.log(max(probabilities[truth], 1e-15))),
        "inner_best_log_loss": inner_loss,
        "inner_n_folds": n_folds,
        **parameter_columns(params, "best_"),
    }
    record.update({f"prob_{c}": float(p) for c, p in zip(classes, probabilities)})
    return record


def evaluate_task(task):
    """One pool task: either an outer LOO prediction or full-data Optuna search."""
    fold, train_idx, test_idx, X, y, lengths, taxa, classes, cfg = task
    full_data = test_idx is None
    train_y = y[train_idx]

    if np.unique(train_y).size < 2:
        # Valid only for an outer holdout of a singleton category in a binary trait.
        prediction = predict_record(
            None, X[test_idx], int(test_idx[0]), taxa, y, classes, train_y, "nested"
        )
        return "outer", (prediction, [])

    search, n_folds = run_optuna(
        X[train_idx],
        train_y,
        lengths,
        cfg,
        seed=cfg.seed + (len(taxa) if full_data else fold),
        refit=not full_data,
    )
    if full_data:
        return "full", {
            "params": search.best_params_,
            "log_loss": float(-search.best_score_),
            "n_folds": n_folds,
            "trials": trial_records(search, "full_data"),
        }

    test_i = int(test_idx[0])
    prediction = predict_record(
        search.best_estimator_,
        X[test_idx],
        test_i,
        taxa,
        y,
        classes,
        train_y,
        "nested",
        search.best_params_,
        -float(search.best_score_),
        n_folds,
    )
    return "outer", (prediction, trial_records(search, "outer", str(taxa[test_i])))


def summarize(predictions, evaluation, n_classes):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    data = predictions.loc[predictions.evaluation == evaluation]
    seen = data.true_class_seen_in_training.to_numpy(dtype=bool)
    return {
        "evaluation": evaluation,
        "n_genera": len(data),
        "n_classes": n_classes,
        "accuracy": accuracy_score(data.true_label, data.predicted_label),
        "macro_f1": f1_score(
            data.true_label, data.predicted_label, average="macro", zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(data.true_label, data.predicted_label),
        "log_loss": data.log_loss.mean(),
        "log_loss_seen_classes": data.log_loss.to_numpy()[seen].mean() if seen.any() else np.nan,
        "n_unseen_class_folds": int((~seen).sum()),
        "n_unconverged_selected_fits": int((data.fit_converged == False).sum()),
        "independent_evaluation": evaluation == "nested",
    }


def plot_results(predictions, classes, output):
    # Only the parent process needs the heavy plotting imports.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    labels = [str(c) for c in classes]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, evaluation, title in (
        (axes[0], "nested", "Nested LOO (independent)"),
        (axes[1], "fixed_posthoc", "Fixed parameters (post-hoc)"),
    ):
        subset = predictions[predictions.evaluation == evaluation]
        matrix = confusion_matrix(subset.true_label, subset.predicted_label, labels=labels)
        ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=45,
        )
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=250)
    plt.close(fig)


def main():
    # Import parent-only dependencies here; spawned workers won't load them.
    import pandas as pd
    import skbio
    from common import parse_config
    from sklearn.preprocessing import LabelEncoder
    from tqdm.auto import tqdm

    snakemake = globals().get("snakemake")
    cfg = parse_config(Config, snakemake)
    if cfg.n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    workers = max(1, int(snakemake.threads)) if snakemake is not None else 1

    tree = skbio.read(cfg.input_tree, format="newick", into=skbio.TreeNode)
    traits = pd.read_csv(cfg.input_trait_data)
    if traits.worms_genus.duplicated().any():
        raise ValueError("Trait table contains duplicate genus names")
    if cfg.trait_column not in traits.columns:
        raise ValueError(f"Trait column not found: {cfg.trait_column}")

    values = traits.set_index("worms_genus")[cfg.trait_column].dropna()
    taxa = np.array([str(tip.name) for tip in tree.tips() if str(tip.name) in values.index])
    if len(taxa) < 3:
        raise ValueError("Fewer than three labeled genera")
    le = LabelEncoder()
    y = le.fit_transform(values.loc[taxa])
    classes = le.classes_
    if len(classes) < 2:
        raise ValueError("The trait must contain at least two categories")
    X, branch_lengths = create_influence_matrix(tree, taxa)

    # Full-data search starts alongside the outer folds; tqdm counts all tasks.
    tasks = [(None, np.arange(len(taxa)), None, X, y, branch_lengths, taxa, classes, cfg)]
    tasks.extend(
        (i, tr, te, X, y, branch_lengths, taxa, classes, cfg)
        for i, (tr, te) in enumerate(LeaveOneOut().split(X, y))
    )
    workers = min(workers, len(tasks))
    print(f"Trait: {cfg.trait_column}; {len(taxa)} genera, {len(classes)} classes")
    print(f"Inner CV: LOO; trials per search: {cfg.n_trials}; processes: {workers}")

    if workers == 1:
        finished = list(
            tqdm(map(evaluate_task, tasks), total=len(tasks), desc="Optuna searches", unit="search")
        )
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            finished = list(
                tqdm(
                    pool.imap_unordered(evaluate_task, tasks, chunksize=1),
                    total=len(tasks),
                    desc="Optuna searches",
                    unit="search",
                )
            )

    outer_results = [result for kind, result in finished if kind == "outer"]
    full_results = [result for kind, result in finished if kind == "full"]
    if len(full_results) != 1:
        raise RuntimeError("The full-data search did not return exactly one result")
    full = full_results[0]
    taxon_order = {name: i for i, name in enumerate(taxa)}
    outer_results.sort(key=lambda result: taxon_order[result[0]["genus"]])
    nested = [row for row, _ in outer_results]
    trials = [record for _, rows in outer_results for record in rows] + full["trials"]

    # Fixed-parameter LOO remains diagnostic only: full-data labels chose the parameters.
    base_model = make_pipeline(branch_lengths, cfg.seed).set_params(**full["params"])
    fixed = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        for tr, te in tqdm(LeaveOneOut().split(X, y), total=len(taxa), desc="Fixed LOO"):
            estimator = None
            if np.unique(y[tr]).size >= 2:
                estimator = clone(base_model).fit(X[tr], y[tr])
            fixed.append(
                predict_record(
                    estimator,
                    X[te],
                    int(te[0]),
                    taxa,
                    y,
                    classes,
                    y[tr],
                    "fixed_posthoc",
                    full["params"],
                    full["log_loss"],
                    full["n_folds"],
                )
            )

    predictions = pd.DataFrame(nested + fixed)
    summary = pd.DataFrame(
        [
            summarize(predictions, "nested", len(classes)),
            summarize(predictions, "fixed_posthoc", len(classes)),
        ]
    )
    summary["trait"] = cfg.trait_column
    summary["n_trials_per_search"] = cfg.n_trials
    summary["inner_cv"] = "loo"
    summary["full_data_cv_log_loss"] = full["log_loss"]
    for key, value in parameter_columns(full["params"], "final_").items():
        summary[key] = value

    for path in (cfg.output_predictions, cfg.output_sweep, cfg.output_summary, cfg.output_plot):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(cfg.output_predictions, index=False)
    pd.DataFrame(trials).to_csv(cfg.output_sweep, index=False)
    summary.to_csv(cfg.output_summary, index=False)
    plot_results(predictions, classes, cfg.output_plot)

    print("Final parameters:", full["params"])
    print(summary[["evaluation", "accuracy", "macro_f1", "log_loss"]].to_string(index=False))
    print("Report only the 'nested' results as independent evaluation.")


if __name__ == "__main__":
    main()
