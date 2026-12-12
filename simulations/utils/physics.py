"""
physics.py
==========
Physical helper functions shared across simulation files.

Includes:
  - n_thermal: mean thermal photon number
  - thermal_steady_state: equilibrium population
  - exchange_rate: Solomon exchange rate (thermally modified)
  - T2_from_rates: compute T2 from T1 and pure dephasing rate
  - gamma_phi_from_T2: compute pure dephasing rate from T1, T2
  - make_params: build a consistent parameter dict from physical timescales
"""

import numpy as np


def n_thermal(freq_GHz: float, temp_K: float) -> float:
    """
    Mean thermal photon number: n_th = 1/(exp(hbar*2pi*f/kT) - 1)
    Uses hbar*2pi/kB = 0.04802 K/GHz.

    Examples:
        n_thermal(5.0, 0.020) -> ~6e-6  (5 GHz qubit at 20 mK)
        n_thermal(5.0, 0.100) -> ~0.10  (5 GHz qubit at 100 mK)
    """
    if temp_K <= 0:
        return 0.0
    x = freq_GHz * 0.04802 / temp_K
    return 1.0 / (np.exp(x) - 1.0)


def thermal_steady_state(n_th: float) -> float:
    """
    Thermal equilibrium excited-state population.
    P_ss = n_th / (2*n_th + 1)
    At n_th=0: 0.0. At n_th->inf: 0.5.
    """
    return n_th / (2.0 * n_th + 1.0)


def gamma_coh(gamma_q, gamma_t, gamma_phi_q=0.0, gamma_phi_t=0.0,
              n_th_q=0.0, n_th_t=0.0) -> float:
    """
    Decay rate of the qubit-TLS coherence c = rho_{eg,ge}:
    gamma_coh = [gamma_q(2n_q+1) + gamma_t(2n_t+1)]/2 + gamma_phi_q + gamma_phi_t
              = 1/T2_q + 1/T2_t
    """
    return (0.5 * (gamma_q * (2 * n_th_q + 1) + gamma_t * (2 * n_th_t + 1))
            + gamma_phi_q + gamma_phi_t)


def exchange_rate(g: float, delta: float, gamma_c: float) -> float:
    """
    Solomon exchange rate, Gamma = 2 g^2 gamma_coh / (Delta^2 + gamma_coh^2).
    """
    return 2.0 * g**2 * gamma_c / (delta**2 + gamma_c**2)


def T2_from_rates(gamma1: float, gamma_phi: float) -> float:
    """
    T2 from the total population decay rate and the pure dephasing rate.

    1/T2 = gamma1/2 + gamma_phi

    gamma1 is the TOTAL population decay rate 1/T1 = gamma*(2*n_th+1)
    (relaxation + thermal excitation), matching the jump operators
    sqrt(gamma(n+1)) s-, sqrt(gamma n) s+, sqrt(gamma_phi/2) sz.
    At gamma_phi=0: T2 = 2*T1.
    """
    return 1.0 / (gamma1 / 2 + gamma_phi)


def gamma_phi_from_T2(gamma1: float, T2: float) -> float:
    """
    Pure dephasing rate for a desired T2, given the total decay rate
    gamma1 = 1/T1 = gamma*(2*n_th+1).

    gamma_phi = 1/T2 - gamma1/2

    Raises ValueError if T2 > 2*T1 (physically impossible).
    """
    T1 = 1.0 / gamma1
    if T2 > 2 * T1 * (1 + 1e-9):
        raise ValueError(
            f"T2={T2:.2f} > 2*T1={2*T1:.2f} — physically impossible. "
            f"Maximum T2 is 2*T1.")
    return max(1.0 / T2 - gamma1 / 2, 0.0)


def make_params(
    wq:          float,
    wt:          float,
    gamma_q:     float,
    gamma_t:     float,
    T2_q:        float = None,
    T2_t:        float = None,
    n_th_q:      float = 0.0,
    n_th_t:      float = 0.0,
) -> dict:
    """
    Build a consistent parameter dict from physical timescales.

    If T2_q is given, computes gamma_phi_q automatically.
    If T2_q is None, assumes gamma_phi=0 (T2 = 2*T1, Lindblad limit).

    Parameters
    ----------
    wq, wt    : transition frequencies
    gamma_q   : qubit bare relaxation rate (1/T1_q = gamma_q*(2*n_th_q+1))
    gamma_t   : TLS bare relaxation rate   (1/T1_t = gamma_t*(2*n_th_t+1))
    T2_q      : qubit total dephasing time (optional)
    T2_t      : TLS total dephasing time   (optional)
    n_th_q    : thermal photon number at qubit frequency
    n_th_t    : thermal photon number at TLS frequency

    Returns
    -------
    dict with keys: wq, wt, gamma_q, gamma_t, gamma_phi_q, gamma_phi_t,
                    n_th_q, n_th_t, T1_q, T1_t, T2_q, T2_t
    """
    # Thermal T1 (Ch. 2): 1/T1 = gamma*(2*n_th+1)
    gamma1_q = gamma_q * (2.0 * n_th_q + 1.0)
    gamma1_t = gamma_t * (2.0 * n_th_t + 1.0)
    T1_q = 1.0 / gamma1_q
    T1_t = 1.0 / gamma1_t

    if T2_q is not None:
        gamma_phi_q = gamma_phi_from_T2(gamma1_q, T2_q)
    else:
        gamma_phi_q = 0.0
        T2_q = 2 * T1_q   # Lindblad limit

    if T2_t is not None:
        gamma_phi_t = gamma_phi_from_T2(gamma1_t, T2_t)
    else:
        gamma_phi_t = 0.0
        T2_t = 2 * T1_t

    return {
        'wq':          wq,
        'wt':          wt,
        'gamma_q':     gamma_q,
        'gamma_t':     gamma_t,
        'gamma_phi_q': gamma_phi_q,
        'gamma_phi_t': gamma_phi_t,
        'n_th_q':      n_th_q,
        'n_th_t':      n_th_t,
        'T1_q':        T1_q,
        'T1_t':        T1_t,
        'T2_q':        T2_q,
        'T2_t':        T2_t,
    }


def params_label(p: dict) -> str:
    """
    One-line label for a parameter dict — for figure titles and filenames.
    """
    return (f"T1q={p['T1_q']:.0f} T2q={p['T2_q']:.0f} "
            f"T1t={p['T1_t']:.0f} T2t={p['T2_t']:.0f} "
            f"nth={p['n_th_q']:.3f}")
