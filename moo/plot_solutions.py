import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from robot_utils import get_eff_pos, theor_space
from pathlib import Path
from data_utils import read_dataset
DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset_regressao_energia.csv"


def plot_nsgaii_solutions(res, init_angles, goal_pos, n_teorico=10000, mostrar_teorico=True, mostrar_experimentos=True):
    # 1. Calcula posições 3D (já com o get_eff_pos corrigido)
    pos_pareto = np.atleast_2d(get_eff_pos(res.X, from_moo=True))
    pos_init = np.atleast_2d(get_eff_pos(np.array([init_angles]), from_moo=True))[0]
    goal_pos = np.asarray(goal_pos)

    erros = res.F[:, 0]
    energias = res.F[:, 1]

    # Texto detalhado ao passar o mouse sobre cada solução
    hover_text = [
        f"Erro pos: {err:.4f} m<br>"
        f"Energia: {eng:.2f} J<br>"
        f"Ângulos: {np.round(ang, 1)}"
        for err, eng, ang in zip(erros, energias, res.X)
    ]

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        subplot_titles=("Soluções no Espaço de Trabalho 3D", "Fronteira de Pareto (Erro vs. Energia)"),
        column_widths=[0.6, 0.4]
    )

    if mostrar_teorico:
        pos_teo = theor_space(n_teorico)
        fig.add_trace(
            go.Scatter3d(
                x=pos_teo[:, 0], y=pos_teo[:, 1], z=pos_teo[:, 2],
                mode="markers",
                name="Espaço teórico",
                marker=dict(size=2, color="coral", opacity=0.15),
            ),
            row=1, col=1,
        )

    if mostrar_experimentos:
        df_exp = read_dataset(DATASET_PATH, remove_calibration=True)
        pos_exp = np.atleast_2d(get_eff_pos(df_exp))
        fig.add_trace(
            go.Scatter3d(
                x=pos_exp[:, 0], y=pos_exp[:, 1], z=pos_exp[:, 2],
                mode="markers",
                name="Posições estimadas dos experimentos",
                marker=dict(size=3, color="darkcyan", opacity=0.55),
            ),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter3d(
            x=[pos_init[0]], y=[pos_init[1]], z=[pos_init[2]],
            mode="markers",
            name="Posição Inicial",
            marker=dict(size=7, color="dodgerblue", symbol="square"),
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter3d(
            x=[goal_pos[0]], y=[goal_pos[1]], z=[goal_pos[2]],
            mode="markers",
            name="Alvo (goal_pos)",
            marker=dict(size=8, color="red", symbol="diamond"),
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter3d(
            x=pos_pareto[:, 0], y=pos_pareto[:, 1], z=pos_pareto[:, 2],
            mode="markers",
            name="Soluções NSGA-II",
            text=hover_text,
            hoverinfo="text",
            marker=dict(
                size=5,
                color=energias,
                colorscale="Viridis",
                colorbar=dict(title="Energia (J)", x=0.56, len=0.75),
                opacity=0.95,
            ),
        ),
        row=1, col=1
    )

    # --- Gráfico 2: Fronteira de Pareto 2D ---
    ordem = np.argsort(erros)
    fig.add_trace(
        go.Scatter(
            x=erros[ordem],
            y=energias[ordem],
            mode="lines+markers",
            name="Fronteira de Pareto",
            text=[hover_text[i] for i in ordem],
            hoverinfo="text",
            marker=dict(size=7, color=energias[ordem], colorscale="Viridis"),
            line=dict(color="gray", width=1),
            showlegend=False,
        ),
        row=1, col=2
    )

    fig.update_layout(
        title="Otimização Multiobjetivo (NSGA-II) — Cinemática Inversa e Energia",
        width=1300,
        height=700,
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
        ),
        xaxis_title="Erro de Posição (m)",
        yaxis_title="Energia Predita (J)",
        legend=dict(yanchor="top", y=0.95, xanchor="left", x=0.01, itemsizing="constant"),
    )

    fig.show()