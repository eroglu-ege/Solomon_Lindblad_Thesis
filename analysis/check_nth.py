"""
check_nth.py -- how much does the thermal occupation n_th = 0.1 change the results?

Repeats the three Chapter-4 sweeps (reduced grids) with n_th = 0 and compares
them with n_th = 0.1 (default) at the same g/gamma_coh (or g/Delta).
Cited in Sec. 3.2 and 6.3.

Output: data/check_nth_log.txt
Run:    cd analysis && python3 check_nth.py
"""
import numpy as np
from common import compare, GAMMA_Q, GAMMA_T, DATA
from utils.physics import make_params, gamma_coh

LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def params_n(n, T2_ratio=None, Delta=0.0):
    """Same as common.params(), but with n_th = n."""
    if T2_ratio is None:
        p = make_params(wq=1.0, wt=1.0 - Delta, gamma_q=GAMMA_Q, gamma_t=GAMMA_T,
                        n_th_q=n, n_th_t=n)
    else:
        T1q = 1.0 / (GAMMA_Q * (2 * n + 1))
        T1t = 1.0 / (GAMMA_T * (2 * n + 1))
        p = make_params(wq=1.0, wt=1.0 - Delta, gamma_q=GAMMA_Q, gamma_t=GAMMA_T,
                        T2_q=T2_ratio * T1q, T2_t=T2_ratio * T1t, n_th_q=n, n_th_t=n)
    p['gamma_coh'] = gamma_coh(p['gamma_q'], p['gamma_t'], p['gamma_phi_q'],
                               p['gamma_phi_t'], p['n_th_q'], p['n_th_t'])
    return p


def run(p, g, Delta=0.0, t_end=1000):
    Om = np.sqrt(Delta**2 + 4 * g**2)
    n = int(max(1000, 40 * t_end * Om / (2 * np.pi)))
    r = compare(p, g, t_end, n)
    return r['deltaP'], r['C_max']


def rel(a, b):
    return (a - b) / b


# A: coupling sweep at the same g/gamma_coh
log('A) coupling, Delta = 0: delta_P and C_max at the same g/gamma_coh')
X = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 11.0])
res = {}
for n in [0.1, 0.0]:
    p = params_n(n)
    res[n] = np.array([run(p, x * p['gamma_coh']) for x in X])
    log(f'  n_th = {n}: gamma_coh = {p["gamma_coh"]:.5f}')
for k, x in enumerate(X):
    log(f'  x = {x:<5}: dP {res[0.1][k,0]:.3e} (n=0.1) {res[0.0][k,0]:.3e} (n=0)  '
        f'rel {rel(res[0.0][k,0], res[0.1][k,0]):+.0%}   '
        f'C_max rel {rel(res[0.0][k,1], res[0.1][k,1]):+.0%}')
small = X <= 0.3
for n in [0.1, 0.0]:
    s = np.polyfit(np.log(X[small]), np.log(res[n][small, 0]), 1)[0]
    sc = np.polyfit(np.log(X[small]), np.log(res[n][small, 1]), 1)[0]
    log(f'  slopes (x <= 0.3), n_th = {n}: dP {s:.2f}, C_max {sc:.2f}')

# B: detuning, g/gamma_coh = 5.6 fixed, compare at the same g/Delta
log()
log('B) detuning, g/gamma_coh = 5.6: delta_P at the same g/Delta')
gD = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
resB = {}
for n in [0.1, 0.0]:
    p0 = params_n(n)
    g = 5.6 * p0['gamma_coh']
    resB[n] = np.array([run(params_n(n, Delta=g / r), g, Delta=g / r)[0] for r in gD])
for k, r in enumerate(gD):
    log(f'  g/Delta = {r:<4}: {resB[0.1][k]:.3e} (n=0.1) {resB[0.0][k]:.3e} (n=0)  '
        f'rel {rel(resB[0.0][k], resB[0.1][k]):+.0%}')

# C: dephasing, three couplings, compare at the same T1/T2
log()
log('C) dephasing: delta_P at the same T1/T2, same g/gamma_coh^(0)')
for x0 in [0.28, 0.56, 1.67]:
    line = []
    for T1T2 in [0.5, 2.0, 10.0]:
        vals = {}
        for n in [0.1, 0.0]:
            g = x0 * params_n(n)['gamma_coh']
            vals[n] = run(params_n(n, T2_ratio=1.0 / T1T2), g, t_end=1200)[0]
        line.append(f'T1/T2={T1T2:<4}: rel {rel(vals[0.0], vals[0.1]):+.0%}')
    log(f'  x0 = {x0}: ' + ',  '.join(line))

open(f'{DATA}/check_nth_log.txt', 'w').write('\n'.join(LOG) + '\n')
log('done')
