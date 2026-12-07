from pathlib import Path

import plotly.graph_objects as go

from data_utils import read_dataset
from robot_utils import get_eff_pos, theor_space


FILENAME = Path(__file__).with_name("dataset_regressao_energia.csv")


def build_workspace_figure(filename=FILENAME, n_teorico=20_000):
    df = read_dataset(filename, remove_calibration=True)
    pos_exp = get_eff_pos(df)
    pos_teo = theor_space(n_teorico)

    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=pos_teo[:, 0],
        y=pos_teo[:, 1],
        z=pos_teo[:, 2],
        mode="markers",
        name="Espaço de trabalho teórico",
        marker=dict(size=2, color="coral", opacity=0.3),
    ))

    fig.add_trace(go.Scatter3d(
        x=pos_exp[:, 0],
        y=pos_exp[:, 1],
        z=pos_exp[:, 2],
        mode="markers",
        name="Posições estimadas dos experimentos",
        marker=dict(size=2.5, color="darkcyan", opacity=0.7),
    ))

    fig.update_layout(
        title="Espaço de trabalho e pontos experimentais",
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


if __name__ == "__main__":
    build_workspace_figure().show()