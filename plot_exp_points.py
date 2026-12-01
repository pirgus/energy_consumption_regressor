# @title
from robot_utils import get_eff_pos, theor_space
import plotly.graph_objects as go

import numpy as np
from data_utils import read_dataset
FILENAME = "dataset_regressao_energia.csv"


X, y = read_dataset(FILENAME)
pos_exp = get_eff_pos(X, y)


# ==============================================================================
# GERAÇÃO DE PONTOS RANDÔMICOS DO WORKSPACE
# ==============================================================================
# quantidade de pontos aleatórios para serem gerados do workspace
N_teorico = 20000
pos_teo = theor_space(N_teorico)

# ==============================================================================


# ==============================================================================
# PLOT COMPARATIVO DOS DADOS EXPERIMENTAIS E WORKSPACE TEORICO
# ==============================================================================
fig = go.Figure()

# Espaço Teórico
fig.add_trace(
    go.Scatter3d(
        x=pos_teo[:, 0],
        y=pos_teo[:, 1],
        z=pos_teo[:, 2],
        mode="markers",
        name="Espaço Teórico (" + str(int(N_teorico/1000)) + "k)",
        marker=dict(
            size=2,
            color="coral",
            opacity=0.3,
        ),
    )
)

# Pontos Experimentais Alcançados
fig.add_trace(
    go.Scatter3d(
        x=pos_exp[:, 0],
        y=pos_exp[:, 1],
        z=pos_exp[:, 2],
        mode="markers",
        name="Experimentos Reais",
        marker=dict(
            size=2.5,
            color="darkcyan",
            opacity=0.7,
        ),
    )
)

# Ajustes de Layout e Exibição
fig.update_layout(
    title="Comparação: Espaço de Trabalho Teórico vs. Experimentos Reais",
    width=800,
    height=800,
    scene=dict(
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        zaxis_title="Z (m)",
        aspectmode="data",  # Mantém as proporções reais do robô sem distorção

    ),
    #scene_camera=dict(
    #    eye=dict(x=0, y=-2.5, z=0),
    #    up=dict(x=0, y=0, z=1),
    #    projection=dict(type="orthographic"),
    #), # visao XZ
    legend=dict(
        yanchor="top",
        y=0.95,
        xanchor="left",
        x=0.05,
        itemsizing="constant",  # Mantém os ícones da legenda visíveis
        font=dict(
            size=14,
        )

    ),
    margin=dict(l=0, r=0, b=0, t=40),
)

fig.show()
pos_exp