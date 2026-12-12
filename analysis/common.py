"""
common.py -- shared helpers for the thesis figures (Ch. 3-4).

One function, compare(), runs the Lindblad model and the Solomon model with
identical parameters and returns the two comparison measures of Sec. 3.3:

    delta_P = max_t |P_q^L(t) - P_q^S(t)|          (population error)
    C_max   = max_t C_l1(rho(t)),  C_l1 = 2|c|     (peak l1-coherence)

Run every script from inside analysis/.
"""
import os
import sys

import numpy as np
import matplotlib as mpl

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))

from qubit_tls.lindblad import evolve as lindblad_evolve   # noqa: E402
from qubit_tls.solomon import evolve as solomon_evolve     # noqa: E402
from utils.physics import make_params, gamma_coh           # noqa: E402

DATA = os.path.join(ROOT, 'data')
FIGS = os.path.join(ROOT, 'figures')
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

# Default parameters (Table 3.1)
GAMMA_Q = 0.01
GAMMA_T = 0.005
N_TH = 0.1

# Colours: Lindblad = reference (blue, solid), Solomon = approximation (orange, dashed)
C_L = '#1f6fb4'
C_S = '#e07b00'
C_COH = '#6a3d9a'


def style():
    """Thesis figure style: serif (Computer Modern) maths, thin lines."""
    mpl.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'font.size': 10,
        'axes.labelsize': 10,
        'legend.fontsize': 8.5,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'lines.linewidth': 1.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'savefig.bbox': 'tight',
        'savefig.dpi': 300,
    })


def params(T2_ratio=None, Delta=0.0):
    """
    Default parameters; T2_ratio = T2/T1 applied to qubit and TLS
    (None = no pure dephasing, T2 = 2 T1). Delta = omega_q - omega_t.
    """
    if T2_ratio is None:
        p = make_params(wq=1.0, wt=1.0 - Delta, gamma_q=GAMMA_Q, gamma_t=GAMMA_T,
                        n_th_q=N_TH, n_th_t=N_TH)
    else:
        T1q = 1.0 / (GAMMA_Q * (2 * N_TH + 1))
        T1t = 1.0 / (GAMMA_T * (2 * N_TH + 1))
        p = make_params(wq=1.0, wt=1.0 - Delta, gamma_q=GAMMA_Q, gamma_t=GAMMA_T,
                        T2_q=T2_ratio * T1q, T2_t=T2_ratio * T1t,
                        n_th_q=N_TH, n_th_t=N_TH)
    p['gamma_coh'] = gamma_coh(p['gamma_q'], p['gamma_t'], p['gamma_phi_q'],
                               p['gamma_phi_t'], p['n_th_q'], p['n_th_t'])
    p['Delta'] = Delta
    return p


MODEL_KEYS = ['wq', 'wt', 'gamma_q', 'gamma_t', 'gamma_phi_q', 'gamma_phi_t',
              'n_th_q', 'n_th_t']


def compare(p, g, t_end, n_steps):
    """Run both models with identical parameters on the same time grid."""
    kw = {k: p[k] for k in MODEL_KEYS}
    L = lindblad_evolve(**kw, g=g, t_end=t_end, n_steps=n_steps)
    S = solomon_evolve(**kw, g=g, t_end=t_end, n_steps=n_steps, P_q0=1.0, P_t0=0.0)
    assert np.allclose(L['t'], S['t'])
    C_l1 = 2.0 * L['coherence']
    return {
        't': L['t'],
        'Pq_L': L['P_e_q'], 'Pt_L': L['P_e_t'],
        'Pq_S': S['P_e_q'], 'Pt_S': S['P_e_t'],
        'C_l1': C_l1,
        'deltaP': float(np.max(np.abs(L['P_e_q'] - S['P_e_q']))),
        'C_max': float(np.max(C_l1)),
        'states': L['states'],
    }


def l1_full(rho):
    """Full l1-norm of coherence: sum of |off-diagonal| elements."""
    m = rho.full()
    return float(np.sum(np.abs(m)) - np.sum(np.abs(np.diag(m))))
