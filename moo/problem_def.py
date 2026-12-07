import numpy as np
from pymoo.core.problem import Problem
from robot_utils import get_eff_pos_from_servos

class EnergyAwareIK(Problem):
    def __init__(self, init_angles, goal_pos, regressor, use_derived=True):
        xl = np.array([0.0, 125.0, 0.0, 0.0, 30.0])
        xu = np.array([180.0, 180.0, 180.0, 180.0, 85.0])

        super().__init__(n_var=5, n_obj=2, n_ieq_constr=0, xl=xl, xu=xu)

        self.init_angles = np.asarray(init_angles, dtype=float)
        self.goal_pos = np.asarray(goal_pos, dtype=float)
        self.regressor = regressor
        self.use_derived = use_derived

    def _build_features(self, X_final):
        n_pop = X_final.shape[0]
        X_ini = np.tile(self.init_angles, (n_pop, 1))
        deltas = X_final - X_ini

        base_cols = []
        for i in range(5):
            base_cols.extend([X_ini[:, i], X_final[:, i]])
        X_feat = np.column_stack(base_cols)

        if self.use_derived:
            abs_deltas = np.abs(deltas)
            sum_abs = abs_deltas.sum(axis=1, keepdims=True)
            max_abs = abs_deltas.max(axis=1, keepdims=True)
            X_feat = np.hstack([X_feat, abs_deltas, sum_abs, max_abs])

        return X_feat

    def _evaluate(self, X, out, *args, **kwargs):
        pos_reached = get_eff_pos_from_servos(X)
        position_error = np.linalg.norm(pos_reached - self.goal_pos, axis=1)
        predicted_energy = self.regressor.predict(self._build_features(X))
        out["F"] = np.column_stack([position_error, predicted_energy])