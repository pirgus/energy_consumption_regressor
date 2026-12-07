# Energy Prediction and Movement Multiobjective Optimization of a Humanoid Robotic Arm

<p align="center"><strong>Powered by</strong></p>

<p align="center">
  <a href="https://github.com/petercorke/robotics-toolbox-python">
    <img src="https://raw.githubusercontent.com/petercorke/robotics-toolbox-python/main/docs/figs/RobToolBox_RoundLogoB.png"
         alt="Robotics Toolbox for Python" height="52">
  </a>
  &nbsp;&nbsp;
  <a href="https://scikit-learn.org/">
    <img src="https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/logos/scikit-learn-logo-without-subtitle.svg"
         alt="scikit-learn" height="52">
  </a>
  &nbsp;&nbsp;
  <a href="https://pymoo.org/">
    <img src="https://raw.githubusercontent.com/anyoptimization/pymoo-data/main/logo.png"
         alt="pymoo" height="52">
  </a>
</p>

The project uses motion data from the InMoov arm to train a regressor that predicts energy consumption. NSGA-II (with MOPSO-CD coming soon) then uses this regressor to find final servo configurations that balance two goals: minimizing end-effector position error and predicted energy consumption.

## Project Organization

| File | Responsibility |
| --- | --- |
| `model_c.py` | Runs the machine learning workflow, from loading predictions to testing the selected regressor. |
| `model_evaluation.py` | Generates out-of-sample predictions, computes metrics, and provides residual diagnostics. |
| `chosen_model_train.py` | Defines the regressors and their hyperparameter grids, splits the dataset by cube, and trains, tests, and saves the selected candidate. |
| `data_utils.py` | Reads the dataset, filters out calibration experiments, and prepares the regression features and target. |
| `data_split.py` | Assigns end-effector positions to cubes in the workspace. |
| `robot_utils.py` | Converts servo angles and computes forward kinematics. |
| `plot_exp_points.py` | Plots the theoretical workspace and the experimental points. |
| `moo/nsgaii.py` | Loads the trained regressor and runs NSGA-II. |
| `moo/problem_def.py` | Defines the servo limits and computes the two objectives. |
| `moo/plot_solutions.py` | Displays the resulting solutions and their corresponding positions in the workspace. |

## Setup

Run the commands from the repository root. Place `dataset_regressao_energia.csv` in that directory and install the dependencies in the project's virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The fold configuration uses `GroupKFold` with `shuffle` and `random_state`, which are available in scikit-learn 1.6 and later. Use the same environment to train the regressor and load it in NSGA-II.

## 1. Evaluate, Train, and Test the Regressor

```bash
mkdir -p figs
python model_c.py
```

The `figs/` directory must exist before you run the script because it saves the plots there. The `model_c.py` script performs the following steps:

1. **Prepares the dataset.** It uses the initial and final angles of the five servos, the five absolute angular displacements, the sum of those displacements, and the largest displacement as inputs. The target is `energia_total_J_movimento`, in joules.
2. **Sets aside the test cubes.** `load_split()` calculates the final end-effector position, assigns each movement to a cube, and reserves approximately 20% of the occupied cubes for testing. The proportion of movements may differ from 20%.
3. **Generates or loads predictions.** If `predictions_oof.csv` exists, the script loads it. Otherwise, it runs nested cross-validation with `GroupKFold` at both levels. The inner folds tune the hyperparameters. The outer folds generate predictions for cubes held out from that tuning process.
4. **Summarizes the evaluation.** It prints the metrics for each fold and saves one residual plot per model in `figs/`. To compute the exploratory statistical diagnostics separately, use `residual_tests(predictions)` from `model_evaluation.py`.
5. **Tunes and tests the selected candidate.** `train_final_model()` reruns the search for that regressor on the development set, fits the best configuration using all development cubes, and computes MAE, RMSE, and R² on the test cubes. The script saves the regressor to `moo/energy_predict_model.joblib`.

! If you change the dataset, cubes, folds, input features, or hyperparameter grids, rename the predictions CSV before running the script again. The cache avoids repeating the nested evaluation. Final fitting and testing run every time you execute `model_c.py`.

## 2. Run Multiobjective Optimization
To execute the NSGA-II optimization algorithm you have to run it as follows (since the nsgaii.py file imports modules from the main directory):

```bash
python -m moo.nsgaii
```

NSGA-II searches for five final angles within the limits defined in `moo/problem_def.py`. For each solution, it computes the distance from the end effector to the target in meters and predicts the energy consumed by the movement in joules. The run displays the approximate Pareto front, the corresponding positions in the workspace, and up to five solutions ordered by increasing position error. To test another target, adjust the configuration and run the module again with the saved regressor.