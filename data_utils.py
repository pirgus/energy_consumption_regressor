import pandas as pd

def read_dataset(filename, remove_calibration = True, features_goal = False):
    df = pd.read_csv(filename)

    if remove_calibration:
        df = df[df["tipo_teste_nome"] != "calibracao"].copy().reset_index(drop=True)

    if(features_goal):
        return sep_features_goal(df, False)

    return df

def sep_features_goal(df, add_features = True):
    # selecao de variaveis de entrada e alvo de consumo
    colunas_features = []
    for i in range(1, 6):
        colunas_features += [f"servo{i}_angulo_inicial", f"servo{i}_angulo_final"]

    X = df[colunas_features].copy()
    y = df["energia_total_J_movimento"].copy()

    if add_features:
        abs_cols = []
        for i in range(1, 6):
            col_abs = f"servo{i}_abs_delta"
            X[col_abs] = df[f"servo{i}_delta_angulo"].abs()
            abs_cols.append(col_abs)
        X["sum_abs_delta"] = X[abs_cols].sum(axis=1)
        X["max_abs_delta"] = X[abs_cols].max(axis=1)
    return [X, y]

