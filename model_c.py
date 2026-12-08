from model_evaluation import (
        predict_out_of_fold, 
        regression_metrics, 
        plot_residual, 
        paired_model_tests,
        friedman_test
    )
from chosen_model_train import models, load_split, train_final_model
from pathlib import Path
import pandas as pd

csv_path = Path(__file__).resolve().with_name("predictions_oof.csv")
df_dev, df_test = load_split("dataset_regressao_energia.csv")

# get evaluation of all models
if csv_path.exists():
    predictions = pd.read_csv(csv_path)
    print(f"Predictions loaded from {csv_path.name}")
else:
    predictions = predict_out_of_fold(df_dev, models)
    predictions.to_csv("predictions_oof.csv", index=False)
    print(f"Predictions saved to {csv_path.name}")

summary = regression_metrics(predictions, by_fold=True)
print(summary.to_string(index=False))

for config in models:
    fig = plot_residual(predictions, model_name=config["name"])
    fig.savefig("figs/" + config["name"] + "residuals.png", dpi=150)

mse_by_cube, result, mean_ranks = friedman_test(predictions)
print(f"Cubes: {len(mse_by_cube)}")
print(f"Friedman X²({mse_by_cube.shape[1] - 1}) = {result.statistic:.4f}")
print(f"global p-value = {result.pvalue:.6g}")
if(result.pvalue < 0.05):
    print("there is enough exploratory difference evidence regarding the performance of the models as a set")
    comparisons = paired_model_tests(predictions)
    gb_comparisons = comparisons[
        comparisons["model_a"].eq("GradientBoosting") | comparisons["model_b"].eq("GradientBoosting")
    ]
    print(gb_comparisons.to_string(index=False))
print(mean_ranks.rename("posto_medio").to_string())


"""
# train and test chosen model from previous results
chosen_model = summary['model'].iloc[0]

print(f"chosen model form RMSE (mainly): {chosen_model}")

final_model, test_metrics = train_final_model(
    df_dev,
    df_test,
    model_name=chosen_model,
    output_path="moo/energy_predict_model.joblib",
)

print(final_model["best_params"])
print(test_metrics)
"""