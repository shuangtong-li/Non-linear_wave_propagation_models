import numpy as np
import pandas as pd
from scipy.special import iv 
from params import WaveParams1D

def db2neper(alpha_db, power=2):
    """
    Convert absorption from dB / (MHz^power cm) to nepers / m / Hz^power
    """
    return alpha_db * 100 * np.log(10) / 20 * (1e-6)**power

def mendousse(x, t, source_freq, p0, c0, rho0, BonA, alpha_0):
    """
    Compute Mendousse's solution for nonlinear plane wave propagation
    in a thermoviscous medium.
    """

    CONVERGENCE_PERCENTAGE = 0.01
    MIN_NUM_SUM_TERMS = 20
    MOVING_AV = 5

    x = np.asarray(x)
    t = np.asarray(t)

    mach_num = p0 / (rho0 * c0**2)
    beta = 1.0 + BonA / 2.0

    alpha_0 = db2neper(alpha_0, 2)
    alpha = alpha_0 * (2 * np.pi * source_freq)**2

    goldberg_num = beta * mach_num * 2 * np.pi * source_freq / (c0 * alpha)
    p_mendousse = np.zeros_like(x, dtype=float)


    for i in range(len(x)):
        p_term1 = 0.0
        sum_term_contrib = 1.0
        n = 1
        p_prev = np.zeros(MOVING_AV)

        while (sum_term_contrib > CONVERGENCE_PERCENTAGE) or (n < MIN_NUM_SUM_TERMS):

            term = (
                (-1)**(n + 1)
                * n
                * iv(n, goldberg_num / 2)
                * np.exp(-n**2 * alpha * x[i])
                * np.sin(n * 2 * np.pi * source_freq * t[i])
            )

            p_term1 += term

            p_prev = np.roll(p_prev, 1)
            p_prev[0] = p_term1

            if p_term1 != 0:
                sum_term_contrib = 100 * np.abs((p_term1 - np.mean(p_prev)) / p_term1)

            n += 1

        p_term2 = 0.0
        sum_term_contrib = 1.0
        n = 1
        p_prev[:] = 0.0

        while (sum_term_contrib > CONVERGENCE_PERCENTAGE) or (n < MIN_NUM_SUM_TERMS):

            term = (
                (-1)**n
                * iv(n, goldberg_num / 2)
                * np.exp(-n**2 * alpha * x[i])
                * np.cos(n * 2 * np.pi * source_freq * t[i])
            )

            p_term2 += term

            p_prev = np.roll(p_prev, 1)
            p_prev[0] = p_term2

            if p_term2 != 0:
                sum_term_contrib = 100 * np.abs((p_term2 - np.mean(p_prev)) / p_term2)

            n += 1

        if p_term1 != 0:
            p_term1 = 4.0 * p_term1 / goldberg_num

        denom = iv(0, goldberg_num / 2) + 2.0 * p_term2
        p_mendousse[i] = p_term1 / denom

    return p0 * p_mendousse

def func_mendousse(params: WaveParams1D = WaveParams1D()):
    """
    Compute Mendousse solution and save it to an Excel file.
    """

    p_mendousse = mendousse(
        x=np.linspace(0,1,params.Nx),
        t=np.linspace(0,params.t_end,params.Nt),
        source_freq=params.source_freq,
        p0=params.p0,
        c0=params.c0,
        rho0=params.rho0,
        BonA=params.BonA,
        alpha_0=params.alpha_0
    )

    p_mendousse = np.atleast_2d(p_mendousse)
    column_names = [f"Point_{i+1}" for i in range(p_mendousse.shape[1])]

    df = pd.DataFrame(p_mendousse, columns=column_names)
    filename = f"data/1d_exact_py_Nt_{params.Nt}_Nx_{params.Nx}.xlsx"
    df.to_excel(filename, index=False)

    print(f"Row vector saved to: {filename}")

if __name__ == "__main__":
    func_mendousse()