from data_utils import sep_features_goal, read_dataset
from data_split import create_cubes
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from robot_utils import get_eff_pos
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn import linear_model, svm

FILENAME = "dataset_regressao_energia.csv"
df = read_dataset(FILENAME)
X, y = sep_features_goal(df)
pos_exp = get_eff_pos(X)
K = 4
df["cube_id"] = create_cubes(pos_exp, 10, K + 2)

df_dev, df_test = train_test_split(
    df,
    test_size=0.2,
    stratify=df["cube_id"],
    random_state=42,
)

X_dev, y_dev = sep_features_goal(df_dev)
X_dev = X_dev.values
y_dev = y_dev.values
stratified_dev = df_dev["cube_id"].values


skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)
spatial_folds = list(skf.split(X_dev, stratified_dev))

# models to be tested
linearR_model = linear_model.LinearRegression()
lasso_model = linear_model.Lasso()
elasticnN_model = linear_model.ElasticNet(random_state=42)
ridge_model = linear_model.Ridge()
svr_model = svm.SVR()
    # ensemble regressors
gb_model = GradientBoostingRegressor(random_state=42)
rf_model = RandomForestRegressor(random_state=42)
et_model = ExtraTreesRegressor(random_state=42)

test_models = [
    {'model': linearR_model, 'params': {}},
    {'model': lasso_model, 'params': {'alpha':[0.1, 0.5, 1], 'max_iter':[500, 1000, 1500, 2000], }},
    {'model': elasticnN_model, 'params': {'alpha': [0.1, 0.5, 1], 'max_iter':[500, 1000, 1500, 2000], }},
    {'model': ridge_model, 'params': {'alpha':[0.1, 0.5, 1], 'max_iter':[500, 1000, 1500, 2000], 'solver':['svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga']}},
    {'model': svr_model, 'params': {'kernel':['linear', 'rbf']}},
    {'model': gb_model, 'params': {'learning_rate':[0.1, 0.5, 1], 'n_estimators':[100, 150, 200, 250], 'loss':['squared_error', 'absolute_error', 'huber', 'quantile']}},
    {'model': rf_model, 'params': {'n_estimators':[100, 150, 200, 250], 'criterion':['squared_error', 'absolute_error', 'poisson'], }},
    {'model': et_model, 'params': {'n_estimators':[100, 150, 200, 250], 'criterion':['squared_error', 'absolute_error', 'friedman_mse', 'poisson'],}}
]

"""
results = cross_validate(
    model,
    X_dev,
    y_dev,
    cv=spatial_folds,
    scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"],
    return_train_score=True
)

rf_params = {'n_estimators':[100, 125, 150], 'criterion':('squared_error', 'absolute_error', 'poisson')}

clf = GridSearchCV(
    rf_model,
    rf_params,
    cv=spatial_folds
)
"""
# grid search with cross validation on each model
for model_item in test_models:
    clf = GridSearchCV(
        model_item['model'],
        model_item['params'],
        cv=spatial_folds,
        scoring='r2'
    )
    print(f"iteration of {type(model_item['model'])}")
    clf.fit(X_dev, y_dev)
    #print(sorted(clf.cv_results_.keys()))
    #print(f"mean_fit_time = {clf.cv_results_["mean_fit_time"]}")
    #print(f"mean_score_time = {clf.cv_results_["mean_score_time"]}")
    #print(f"mean_score_time = {clf.cv_results_["mean_score_time"]}")
    print(f"{clf.cv_results_["params"][clf.best_index_]}")
    print(f"best score = {clf.best_score_}")



"""
r2 = results["test_r2"]
rmse_val = -results["test_neg_root_mean_squared_error"]
print(results.keys())
print(f"RMSE validation (Spatial {K}-Fold): {rmse_val.mean():.4f} +- {rmse_val.std():.4f}")
print(f"R2 validation (Spatial {K}-Fold): {r2.mean():.4f} +- {r2.std():.4f}")
"""