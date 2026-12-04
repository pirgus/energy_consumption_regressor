from data_utils import sep_features_goal, read_dataset
from data_split import create_cubes
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from robot_utils import get_eff_pos
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn import linear_model, svm
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_squared_error

FILENAME = "dataset_regressao_energia.csv"
df = read_dataset(FILENAME)
X, y = sep_features_goal(df)
pos_exp = get_eff_pos(X)
K = 5
df["cube_id"] = create_cubes(pos_exp, 10, K + 2)

r_state = 10
df_dev, df_test = train_test_split(
    df,
    test_size=0.1,
    stratify=df["cube_id"],
    random_state=r_state,
)

X_dev, y_dev = sep_features_goal(df_dev)

X_test, y_test = sep_features_goal(df_test)
X_dev = X_dev.values
y_dev = y_dev.values
stratified_dev = df_dev["cube_id"].values

skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=r_state)
spatial_folds = list(skf.split(X_dev, stratified_dev))

# linear models
linearR_model = Pipeline([('scaler', StandardScaler()), ('model', linear_model.LinearRegression())])
lasso_model = Pipeline([('scaler', StandardScaler()), ('model', linear_model.Lasso(max_iter=20000, random_state=r_state))])
elasticnN_model = Pipeline([('scaler', StandardScaler()), ('model', linear_model.ElasticNet(max_iter=20000, random_state=r_state))])
ridge_model = Pipeline([('scaler', StandardScaler()), ('model', linear_model.Ridge(random_state=r_state))])

# --- SVR and Ensembles ---
svr_model = Pipeline([('scaler', StandardScaler()), ('model', svm.SVR())])
gb_model = GradientBoostingRegressor(random_state=r_state)
rf_model = RandomForestRegressor(random_state=r_state)
et_model = ExtraTreesRegressor(random_state=r_state)

models = [
    # linear regression
    {
        'name': 'LinearRegression',
        'model': linearR_model,
        'param_grid': {}
    },
    # lasso
    {
        'name': 'Lasso',
        'model': lasso_model,
        'param_grid': {
            'model__alpha': [0.001, 0.01, 0.1, 1, 10],
        }
    },
    # elastic net
    {
        'name': 'ElasticNet',
        'model': elasticnN_model,
        'param_grid': {
            'model__alpha': [0.001, 0.01, 0.1, 1, 10],
            'model__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
        }
    },
    # ridge
    {
        'name': 'Ridge',
        'model': ridge_model,
        'param_grid': {
            'model__alpha': [0.01, 0.1, 1, 10, 100],
        }
    },
    # svr
    {
        'name': 'SVR',
        'model': svr_model,
        'param_grid': [
            {
                'model__kernel': ['linear'],
                'model__C': [0.1, 1, 10, 100],
                'model__epsilon': [0.1, 0.5, 1]
            },
            {
                'model__kernel': ['rbf'],
                'model__C': [1, 10, 50, 100],
                'model__gamma': ['scale', 0.1, 0.01, 0.001],
                'model__epsilon': [0.1, 0.5, 1]
            }
        ]
    },
    # gradient boosting
    {
        'name': 'GradientBoosting',
        'model': gb_model,
        'param_grid': {
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'n_estimators': [100, 200, 300, 400],
            'loss': ['squared_error', 'absolute_error', 'huber']
        }
    },
    # random forest
    {
        'name': 'RandomForest',
        'model': rf_model,
        'param_grid': {
            'n_estimators': [100, 200, 300, 400],
            'max_depth': [None, 10, 20],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 0.5, 1.0],
        }
    },
    # extra trees
    {
        'name': 'ExtraTrees',
        'model': et_model,
        'param_grid': {
            'n_estimators': [100, 200, 300, 400],
            'max_depth': [None, 10, 20],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 0.5, 1.0]
        }
    }
]

# grid search with cross validation on each model
best_configs = []
for model_item in models:
    print(f"\n--- running gridsearch for {model_item['name']} ---")
    clf = GridSearchCV(
        model_item['model'],
        model_item['param_grid'],
        cv=spatial_folds,
        scoring='neg_mean_squared_error',
        verbose=1, # prints progress
        n_jobs=-1 # uses all CPU cores available
    )
    clf.fit(X_dev, y_dev)
    best_score = -clf.best_score_
    print(f"best score (CV): {best_score:.4f} J")
    print(f"best hyperparameters: {clf.best_params_}")
    best_configs.append({
        'name': model_item['name'],
        'best_score_cv': best_score, 
        'best_params': clf.best_params_,
        'best_estimator': clf.best_estimator_
    })

for i in best_configs:
    #print(f"{i['best_score_cv']}, {i['best_estimator']}")
    #print(f"{i['best_estimator'].predict(X_test.values)}")
    y_pred = i['best_estimator'].predict(X_test.values)
    error = root_mean_squared_error(y_test, y_pred)
    print("-----------------------------------------------------")
    print(f"r2 score for {i['name']}: {i['best_estimator'].score(X_test.values, y_test.values):.4f}")
    print(f"test RMSE: {error:.4f}")

"""
r2 = results["test_r2"]
rmse_val = -results["test_neg_root_mean_squared_error"]
print(results.keys())
print(f"RMSE validation (Spatial {K}-Fold): {rmse_val.mean():.4f} +- {rmse_val.std():.4f}")
print(f"R2 validation (Spatial {K}-Fold): {r2.mean():.4f} +- {r2.std():.4f}")
"""