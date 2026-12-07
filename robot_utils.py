import roboticstoolbox as rtb
import numpy as np
import spatialmath as sp

# ==============================================================================
# ÂNGULOS LIMITES PARA O BRAÇO REAL E VIRTUAL
# ==============================================================================
# definicao de angulos minimos e maximos para o ambiente virtual
angles_min_v = np.array([0, -90, -90, 35, -90])
angles_max_v = np.array([-45, 90, 90, 90, 90])


# definicao de angulos minimos e maximos para o ambiente real
angles_min_r = np.array([85, 0, 0, 180, 0])
angles_max_r = np.array([30, 180, 180, 125, 180])
# ==============================================================================


# ==============================================================================
# DEFINIÇÃO DO BRAÇO VIRTUAL A PARTIR DOS PARÂMETROS DE DH (Syed et al 2024).
# ==============================================================================
right_arm = rtb.DHRobot(
    [
        rtb.RevoluteDH(alpha=-(np.pi)/2,  a=0.011783, d=0,             offset=0),
        rtb.RevoluteDH(alpha=(np.pi)/2,  a=0,        d=-0.066104,      offset=(np.pi)/2),
        rtb.RevoluteDH(alpha=(np.pi)/2,  a=0,        d=0.22460,       offset=(np.pi)/2),
        rtb.RevoluteDH(alpha=-(np.pi)/2,   a=0,        d=0,             offset=-0.464),
        rtb.RevoluteDH(alpha=0,           a=0,        d=0.370,         offset=0),
    ],
    name="RightArmInMoov"
)
right_arm.base = sp.SE3(0, 0.25, 0) * sp.SE3.Rx(np.pi/2)

def get_eff_pos_from_servos(q_servos):
    q_servos = np.asarray(q_servos, dtype=float)
    q_dh_real = q_servos[..., ::-1]

    q_virtual = translate_real_to_virtual(
        q_dh_real, angles_min_r, angles_max_r, angles_min_v, angles_max_v
    )
    return np.asarray(right_arm.fkine(np.deg2rad(q_virtual)).t)

def get_eff_pos(X, from_moo=False):
    # ==============================================================================
    # OBTENÇÃO DADOS EXPERIMENTAIS E FK
    # ==============================================================================
    if from_moo:
        return get_eff_pos_from_servos(X)
    
    columns = [f"servo{i}_angulo_final" for i in range(1, 6)]
    return get_eff_pos_from_servos(X[columns].to_numpy())

def translate_real_to_virtual(q_r, min_r, max_r, min_v, max_v):
    q_r = np.asarray(q_r)
    min_r, max_r = np.asarray(min_r), np.asarray(max_r)
    min_v, max_v = np.asarray(min_v), np.asarray(max_v)

    return min_v + ((q_r - min_r) / (max_r - min_r)) * (max_v - min_v)


def theor_space(n_theo):
    # Garante o menor e maior valor por junta (corrige a junta 1 onde min > max numericamente)
    lim_inf = np.minimum(angles_min_v, angles_max_v)
    lim_sup = np.maximum(angles_min_v, angles_max_v)

    # Amostragem uniforme no espaço de juntas
    q_teorico = np.random.uniform(lim_inf, lim_sup, size=(n_theo, 5))

    # Cinemática direta teórica
    T_teo = right_arm.fkine(np.radians(q_teorico))
    pos_teo = T_teo.t

    return pos_teo