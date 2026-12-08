import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from itertools import combinations
from scipy.stats import permutation_test, wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests

from data_utils import sep_features_goal

def predict_out_of_fold(
    df_dev,
    models,
    *,
    outer_folds=5,
    inner_folds=4,
    random_state=10,
    n_jobs=-1
):
    models = tuple(models)
    names =[config["name"] for config in models]
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide at least one model and use unique model names")
    if min(outer_folds, inner_folds) < 2:
        raise ValueError("Outer and inner fold counts must be at least two")

    features, measured = sep_features_goal(df_dev)
    X = features.to_numpy()
    y = measured.to_numpy()
    groups = df_dev["cube_id"]
    #if groups.empty or groups.isna().any() or groups.value_counts().min() < outer_folds:
    #    raise ValueError("Each spatial stratum msut have at least outer_folds rows")

    outer_cv = GroupKFold(
        n_splits=outer_folds, shuffle=True, random_state=random_state
    )

    results = []

    for fold, (train, valid) in enumerate(outer_cv.split(X, groups=groups), start=1):
        train_groups = groups.iloc[train]
        fold_count = min(inner_folds, train_groups.nunique())
        if fold_count < 2:
            raise ValueError(f"Too few samples per spatial stratum in outer fold {fold}")

        inner_cv = GroupKFold(
            n_splits=fold_count, shuffle=True, random_state=random_state + fold
        )
        inner_splits = list(inner_cv.split(X[train], groups=train_groups))

        for config in models:
            print(f"Executing GridSearchCV for {config["name"]} on fold {fold}")
            search = GridSearchCV(
                config["model"],
                config["param_grid"],
                cv=inner_splits,
                scoring="neg_root_mean_squared_error",
                n_jobs=n_jobs,
                error_score="raise"
            )
            search.fit(X[train], y[train])
            predicted = search.predict(X[valid])

            results.append(pd.DataFrame({
                "row_id": df_dev.index.take(valid),
                "model": config["name"],
                "fold": fold,
                "cube_id": groups.iloc[valid].to_numpy(),
                "sum_abs_delta": features["sum_abs_delta"].iloc[valid].to_numpy(),
                "measured_J": y[valid],
                "predicted_J": predicted,
                "residual_J": y[valid] - predicted,
            }))

    return pd.concat(results, ignore_index=True)

def regression_metrics(predictions, *, by_fold=False):
    keys = ["model", "fold"] if by_fold else "model"
    rows = []

    for labels, group in predictions.groupby(keys, sort=False):
        identity = dict(zip(keys, labels)) if by_fold else {"model": labels}
        measured = group["measured_J"]
        predicted = group["predicted_J"]

        rows.append({
            **identity,
            "n": len(group),
            "mae_J": mean_absolute_error(measured, predicted),
            "rmse_J": root_mean_squared_error(measured, predicted),
            "r2": (
                r2_score(measured, predicted, force_finite=False)
                if measured.nunique() > 1
                else np.nan
            ),
            "mean_residual_J": group["residual_J"].mean(),
            "median_residual_J": group["residual_J"].median(),
            "p95_absolute_error_J": group["residual_J"].abs().quantile(0.95),
        })

    return pd.DataFrame(rows).sort_values("rmse_J", ignore_index=True)

def residual_tests(predictions):
    rows = []

    for name, group in predictions.groupby("model", sort=False):
        residual = group["residual_J"]
        if 3 <= len(residual) <= 5000 and residual.nunique() > 1:
            w, normality_p = stats.shapiro(residual)
        else:
            w = normality_p = np.nan

        bands = pd.qcut(group["sum_abs_delta"], 3, duplicates="drop")
        samples = [
            sample.to_numpy()
            for _, sample in residual.groupby(bands, observed=True)
            if len(sample) >= 2
        ]

        f = variance_p = np.nan
        if len(samples) >= 2:
            deviations = [np.abs(sample - np.median(sample)) for sample in samples]
            if any(np.ptp(values) > 0 for values in deviations):
                f, variance_p = stats.levene(*samples, center="median")

        rows.append({
            "model": name,
            "shapiro_W": w,
            "shapiro_p_exploratory": normality_p,
            "brown_forsythe_F": f,
            "brown_forsythe_p_exploratory": variance_p,
            "motion_bands_tested": len(samples),
        })

    return pd.DataFrame(rows)

def plot_residual(predictions, model_name):
    import matplotlib.pyplot as plt

    group = predictions.loc[predictions["model"] == model_name]
    if group.empty:
        raise ValueError(f"No predictions for {model_name!r}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].scatter(group["predicted_J"], group["residual_J"], alpha=0.35)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set(xlabel="Predicted energy (J)", ylabel="Measured - predicted (J)")
    stats.probplot(group["residual_J"], dist="norm", plot=axes[1])
    axes[1].set(ylabel="Ordered residual (J)")
    fig.suptitle(model_name)
    return fig

def friedman_test(predictions):
    residuals = predictions.pivot(
        index=["cube_id", "row_id"],
        columns="model",
        values="residual_J",
    )

    if residuals.shape[1] < 3 or not np.isfinite(residuals.to_numpy()).all():
        raise ValueError("Provide at least 3 models with finite residuals for the same movements")

    mse_by_cube = residuals.pow(2).groupby(level="cube_id").mean()

    result = friedmanchisquare(*mse_by_cube.to_numpy().T)

    mean_ranks = (
        mse_by_cube.rank(axis=1, ascending=True, method="average")
        .mean(axis=0)
        .sort_values()
    )

    return [mse_by_cube, result, mean_ranks]


def paired_model_tests(predictions, *, n_resamples=19_999, random_state=10):
    if predictions[["cube_id", "row_id", "model"]].isna().any().any():
        raise ValueError("There are missing cube ids, movements or models")

    errors = predictions.pivot(
        index=["cube_id", "row_id"],
        columns="model",
        values="residual_J",
    )

    if errors.shape[1] < 2 or not np.isfinite(errors.to_numpy()).all():
        raise ValueError(
            "provide at least two models with finite residuals for the same movements"
        )

    mse_by_cube = errors.pow(2).groupby(level="cube_id").mean()
    if len(mse_by_cube) < 2:
        raise ValueError("the comparison requires at least two cubes")

    rng = np.random.default_rng(random_state)
    rows = []

    for model_a, model_b in combinations(mse_by_cube.columns, 2):
        diff = (mse_by_cube[model_a] - mse_by_cube[model_b]).to_numpy()

        if np.all(diff == 0):
            statistic, p_value = 0.0, 1.0
        else:
            result = wilcoxon(
                diff,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto"
            )
            statistic, p_value = result.statistic, result.pvalue

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "n_cubes": len(diff),
            "mean_delta_mse_J2": diff.mean(),
            "median_delta_mse_J2": np.median(diff),
            "pct_cubes_a_better": 100 * (diff < 0).mean(),
            "p_raw": p_value,
            "wilcoxon_W": statistic,
        })

    results = pd.DataFrame(rows)
    reject, p_holm, _, _ = multipletests(
        results["p_raw"], alpha=0.05, method="holm"
    )
    results["p_holm"] = p_holm
    results["significant_05"] = reject

    return results.sort_values("p_holm", ignore_index=True)