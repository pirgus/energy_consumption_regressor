import joblib
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from .plot_solutions import plot_nsgaii_solutions
import plotly.graph_objects as go
from plot_exp_points import build_workspace_figure
from robot_utils import get_eff_pos_from_servos
from pathlib import Path

from .problem_def import EnergyAwareIK

regressor_obj = joblib.load(
    Path(__file__).with_name("energy_predict_model.joblib")
)
energy_regressor = regressor_obj['model']

init_angles = [90.0, 150.0, 90.0, 90.0, 55.0]
goal_pos = [0.517, 0.512, -0.1428]

problem = EnergyAwareIK(
    init_angles=init_angles,
    goal_pos=goal_pos,
    regressor=energy_regressor,
    use_derived=True
)

algorithm = NSGA2(pop_size=100)
termination = get_termination("n_gen", 150)

res = minimize(
    problem,
    algorithm,
    termination,
    seed=42,
    verbose=True
)

plot_nsgaii_solutions(res, init_angles, goal_pos, n_teorico=10000, )

print(f"\nsolutions on the pareto front: {len(res.F)}")
print(f"top 5 solutions ordered by smallest position error:")
order = np.argsort(res.F[:, 0])
for idx in order[:5]:
    error, energy = res.F[idx]
    angles = np.round(res.X[idx], 2)
    print(f" position error: {error:.4f} | predicted energy: {energy:.2f} J | angles: {angles}")