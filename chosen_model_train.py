import joblib

# local files
from data_utils import sep_features_goal, read_dataset
from data_split import create_cubes
from robot_utils import get_eff_pos

# sklearn
from sklearn import linear_model, svm
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor, 
    ExtraTreesRegressor,
    )
from sklearn.model_selection import (
    StratifiedKFold, 
    GridSearchCV, 
    GroupShuffleSplit,
    GroupKFold,
    )
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from sklearn.tree import DecisionTreeRegressor



FILENAME = "dataset_regressao_energia.csv"
K = 5
r_state = 10

def load_split(filename=FILENAME):
    df = read_dataset(filename)
    X, _ = sep_features_goal(df)
    df["cube_id"] = create_cubes(get_eff_pos(X), n_bins=10, min_samples=1)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=r_state
    )

    dev, test = next(splitter.split(df, groups=df["cube_id"]))
    return df.iloc[dev].copy(), df.iloc[test].copy()

def make_spatial_folds(X, groups):
    splitter = GroupKFold(n_splits=K, shuffle=True, random_state=r_state)
    return list(splitter.split(X, groups=groups))




df = read_dataset(FILENAME)
X, y = sep_features_goal(df)
df["cube_id"] = create_cubes(get_eff_pos(X), n_bins=10, min_samples=5)


splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=r_state)
dev, test = next(splitter.split(df, groups=df["cube_id"]))
df_dev, df_test = df.iloc[dev].copy(), df.iloc[test].copy()

#df_dev, df_test = train_test_split(
#    df,
#    test_size=0.2,
#    stratify=df["cube_id"],
#    random_state=r_state,
#)

X_dev_df, y_dev_df = sep_features_goal(df_dev)

X_test, y_test = sep_features_goal(df_test)
X_dev = X_dev_df.values
y_dev = y_dev_df.values
stratified_dev = df_dev["cube_id"].values

# linear models
linearR_model = Pipeline([
        ('scaler', StandardScaler()),
        ('model', linear_model.LinearRegression())
    ])

lasso_model = Pipeline([
        ('scaler', StandardScaler()), 
        ('model', linear_model.Lasso(max_iter=20000, random_state=r_state))
    ])

elasticnN_model = Pipeline([
        ('scaler', StandardScaler()),
        ('model', linear_model.ElasticNet(max_iter=20000, random_state=r_state))
    ])

ridge_model = Pipeline([
        ('scaler', StandardScaler()), 
        ('model', linear_model.Ridge(random_state=r_state))
    ])

# --- SVR and Ensembles ---
svr_model = Pipeline([('scaler', StandardScaler()), ('model', svm.SVR())])
gb_model = GradientBoostingRegressor(random_state=r_state)
rf_model = RandomForestRegressor(random_state=r_state)
et_model = ExtraTreesRegressor(random_state=r_state)
dt_model = DecisionTreeRegressor(random_state=r_state)

models = [
    # linear regression
    {
        'name': 'LinearRegression',
        'model': linearR_model,
        'param_grid': {
            'model__fit_intercept': [True, False],
            'model__positive': [True, False]
        }
    },
    # lasso
    {
        'name': 'Lasso',
        'model': lasso_model,
        'param_grid': {
            'model__alpha': [ 0.001, 0.01, 0.1, 1, 10],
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
            'subsample': [0.8, 1.0],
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
    },
    {
        'name': 'DecisionTree',
        'model': dt_model,
        'param_grid': {
            'max_depth': [None, 3, 5, 10],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 5]
        }
    }
]


def train_final_model(
        df_dev,
        df_test,
        model_name,
        *,
        output_path="energy_predict_model.joblib",
        n_jobs=-1
):
    selected = next((item for item in models if item["name"] == model_name), None)
    if selected is None:
        raise ValueError(f"Unknown model {model_name!r}. Use a name from models")

    dev_cubes = df_dev["cube_id"]
    test_cubes = df_test["cube_id"]

    if (
        dev_cubes.empty
        or test_cubes.empty
        or dev_cubes.isna().any()
        or test_cubes.isna().any()
    ):
        raise ValueError("Development and test sets must have valid cube IDs")

    if set(dev_cubes).intersection(test_cubes):
        raise ValueError("Development and test sets share spatial cubes")

    X_dev, y_dev = sep_features_goal(df_dev)
    X_test, y_test = sep_features_goal(df_test)

    feature_names = list(X_dev.columns)
    X_dev = X_dev.to_numpy()
    X_test = X_test[feature_names].to_numpy()

    search = GridSearchCV(
        selected["model"],
        selected["param_grid"],
        cv=make_spatial_folds(X_dev, dev_cubes),
        scoring="neg_root_mean_squared_error",
        refit=True,
        n_jobs=n_jobs,
        error_score="raise",
    )

    search.fit(X_dev, y_dev.to_numpy())

    estimator = search.best_estimator_
    y_pred = estimator.predict(X_test)

    test_metrics = {
        "n_samples": len(df_test),
        "n_cubes": test_cubes.nunique(),
        "mae_J": mean_absolute_error(y_test, y_pred),
        "rmse_J": root_mean_squared_error(y_test, y_pred),
        "r2": estimator.score(X_test, y_test),
    }

    final_model = {
        "model": estimator,
        "model_name": model_name,
        "best_params": search.best_params_,
        "score_cv": -search.best_score_,
        "feature_names": feature_names,
    }

    joblib.dump(final_model, output_path, compress=3)
    return final_model, test_metrics

"""
if __name__ == "__main__":
    # grid search with cross validation on each model
    best_configs = []
    for model_item in models:
        print(f"\n--- running gridsearch for {model_item['name']} ---")
        clf = GridSearchCV(
            model_item['model'],
            model_item['param_grid'],
            cv=spatial_folds,
            scoring='neg_root_mean_squared_error',
            verbose=1, # prints progress
            n_jobs=-1 # uses all CPU cores available
        )
        clf.fit(X_dev, y_dev)
        best_score = -clf.best_score_
        print(f"best score (CV): {best_score:.4f} J")
        print(f"best hyperparameters: {clf.best_params_}")
        best_configs.append({
            'name': model_item['name'],
            'best_estimator': clf.best_estimator_,
            'best_score_cv': best_score, 
            'best_params': clf.best_params_,
        })

    best_config = min(best_configs, key=lambda x: x['best_score_cv'])

    final_model = {
        'model': best_config['best_estimator'],
        'model_name': best_config['name'],
        'best_params': best_config['best_params'],
        'score_cv': best_config['best_score_cv'],
        'feature_names': list(X_dev_df.columns)
    }

    print(f"best estimator score: {best_config['best_score_cv']:.4f}")
    print(f"best estimator config: {best_config['best_estimator']}")

    joblib.dump(final_model, "energy_predict_model.joblib", compress=3)

    for i in best_configs:
        y_pred = i['best_estimator'].predict(X_test.values)
        error = root_mean_squared_error(y_test, y_pred)
        print("-----------------------------------------------------")
        print(f"r2 score for {i['name']}: {i['best_estimator'].score(X_test.values, y_test.values):.4f}")
        print(f"test RMSE: {error:.4f}")
"""