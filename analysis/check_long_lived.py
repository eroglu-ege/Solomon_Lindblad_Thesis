"""
check_long_lived.py -- robustness check: does Chapter 4 change for a long-lived TLS?

The Chapter-4 runs use gamma_t = gamma_q/2 (TLS lives only 2x longer than the
qubit). Here the same analysis is repeated with gamma_t/gamma_q = 0.1, 0.01,
0.001 (and 0.5 as a reference that must reproduce fig2_coupling.npz).

Everything else (GAMMA_Q, N_TH, Delta = 0 unless swept, same T2/T1 convention,
same compare() and same measures) is identical to the Chapter-4 scripts.

Output: data/check_long_lived.npz and check_long_lived_log.txt
Run:    cd analysis && python3 check_long_lived.py
"""
import os
import pickle
import numpy as np
from common import compare, GAMMA_Q, N_TH, DATA
from utils.physics import make_params, gamma_coh

LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def params_lt(ratio, T2_ratio=None, Delta=0.0):
    """Same as common.params(), but with gamma_t = ratio * gamma_q."""
    gt = ratio * GAMMA_Q
    if T2_ratio is None:
        p = make_params(wq=1.0, wt=1.0 - Delta, gamma_q=GAMMA_Q, gamma_t=gt,
                        n_th_q=N_TH, n_th_t=N_TH)
    else:
        T1q = 1.0 / (GAMMA_Q * (2 * N_TH + 1))
        T1t = 1.0 / (gt * (2 * N_TH + 1))
        p = make_params(wq=1.0, wt=1.0 - Delta, gamma_q=GAMMA_Q, gamma_t=gt,
                        T2_q=T2_ratio * T1q, T2_t=T2_ratio * T1t,
                        n_th_q=N_TH, n_th_t=N_TH)
    p['gamma_coh'] = gamma_coh(p['gamma_q'], p['gamma_t'], p['gamma_phi_q'],
                               p['gamma_phi_t'], p['n_th_q'], p['n_th_t'])
    return p


# Results are cached in a small file, so the script can be stopped and restarted
# (it continues where it stopped). Delete the cache file to recompute everything.
CACHE_FILE = os.environ.get('CHECK_CACHE', f'{DATA}/check_long_lived_cache.pkl')
try:
    with open(CACHE_FILE, 'rb') as fh:
        CACHE = pickle.load(fh)
except Exception:
    CACHE = {}


def run(p, g, Delta=0.0, t_end=1500):
    key = (round(p['gamma_t'], 12), round(p['gamma_phi_q'], 12), round(p['gamma_phi_t'], 12),
           round(Delta, 12), round(g, 12), t_end)
    if key in CACHE:
        return CACHE[key]
    Om = np.sqrt(Delta**2 + 4 * g**2)
    n = int(max(1500, 40 * t_end * Om / (2 * np.pi)))
    r = compare(p, g, t_end, n)
    CACHE[key] = (r['deltaP'], r['C_max'])
    with open(CACHE_FILE + '.tmp', 'wb') as fh:
        pickle.dump(CACHE, fh)
    os.replace(CACHE_FILE + '.tmp', CACHE_FILE)
    return CACHE[key]


def fit(x, y, sel):
    k = np.polyfit(np.log(x[sel]), np.log(y[sel]), 1)
    return k[0], np.exp(k[1])


def at(x, y, x0):
    o = np.argsort(x)
    return float(np.exp(np.interp(np.log(x0), np.log(x[o]), np.log(y[o]))))


def first_above(x, y, thr):
    o = np.argsort(x)
    x, y = x[o], y[o]
    i = np.argmax(y > thr)
    if y[i] <= thr:
        return np.nan
    if i == 0:
        return x[0]
    return float(np.exp(np.interp(np.log(thr), np.log(y[i - 1:i + 1]),
                                  np.log(x[i - 1:i + 1]))))


out = {}
RATIOS = [0.5, 0.1, 0.01, 0.001]
X = np.logspace(np.log10(0.005), np.log10(11), 30)

# ---------------- A: coupling sweep for each gamma_t/gamma_q ----------------
log('A) coupling sweep, Delta = 0, no pure dephasing')
for ratio in RATIOS:
    p = params_lt(ratio)
    gc = p['gamma_coh']
    res = np.array([run(p, x * gc) for x in X])
    dP, Cm = res[:, 0], res[:, 1]
    out[f'A_{ratio}_dP'], out[f'A_{ratio}_C'], out[f'A_{ratio}_gc'] = dP, Cm, gc
    s, a = fit(X, dP, X < 0.3)
    sc, ac = fit(X, Cm, X < 0.3)
    log(f'  gamma_t/gamma_q = {ratio:<6} gamma_coh = {gc:.5f}  '
        f'(gamma_q(2n+1)/2 / gamma_coh = {GAMMA_Q*(2*N_TH+1)/2/gc:.2f})')
    log(f'    dP: slope {s:.2f}, prefactor {a:.2f}   C_max: slope {sc:.2f}, prefactor {ac:.2f}')
    log(f'    dP at x=0.3: {at(X, dP, 0.3):.4f}   at x=1: {at(X, dP, 1.0):.3f}   '
        f'at x=11: {dP[-1]:.3f}   C_max at x=11: {Cm[-1]:.3f}')
    log(f'    dP > 0.01 from x = {first_above(X, dP, 0.01):.3f},  '
        f'> 0.05 from x = {first_above(X, dP, 0.05):.3f}')

# reference check against the Chapter-4 data
ref = np.load(f'{DATA}/fig2_coupling.npz')
dev = max(abs(at(X, out['A_0.5_dP'], xv) / at(ref['g_over_gamma_coh'], ref['deltaP'], xv) - 1)
          for xv in [0.01, 0.1, 0.3, 1, 3, 10])
log(f'  reference (ratio 0.5) vs fig2_coupling.npz: max relative deviation {dev:.1e}')

# t_end sensitivity for the longest-lived TLS
p = params_lt(0.001)
gc = p['gamma_coh']
for xv in [0.1, 1.0, 11]:
    a1 = run(p, xv * gc, t_end=1500)[0]
    a2 = run(p, xv * gc, t_end=6000)[0]
    log(f'  t_end check (ratio 0.001, x={xv}): dP(1500) = {a1:.5f}, dP(6000) = {a2:.5f}')

# ---------------- B: detuning sweep, long-lived TLS ----------------
RB = 0.01
log()
log(f'B) detuning sweep, gamma_t/gamma_q = {RB}, g/gamma_coh = 5.6 fixed')
p0 = params_lt(RB)
gc = p0['gamma_coh']
g = 5.6 * gc
gD = np.logspace(np.log10(0.05), np.log10(2), 30)
res = np.array([run(params_lt(RB, Delta=g / r), g, Delta=g / r) for r in gD])
dPB, CB = res[:, 0], res[:, 1]
xB = g / np.sqrt((g / gD)**2 + gc**2)
out.update(B_gD=gD, B_dP=dPB, B_C=CB, B_x=xB)
s, a = fit(gD, dPB, gD < 0.12)
log(f'  plateau (g/Delta >= 1): dP = {dPB[gD >= 1].min():.3f} .. {dPB[gD >= 1].max():.3f}')
log(f'  slope over g/Delta < 0.12: {s:.2f};  dP/(g/Delta)^2 at g/Delta = 0.05: '
    f'{dPB[0]/gD[0]**2:.2f};  C_max/(g/Delta) there: {CB[0]/gD[0]:.2f}')
log(f'  dP at g/Delta = 0.05: {dPB[0]:.4f}  (falls below 0.01 at g/Delta = '
    f'{first_above(gD, dPB, 0.01):.3f})')

# ---------------- C: dephasing sweep, long-lived TLS ----------------
log()
log(f'C) dephasing sweep, gamma_t/gamma_q = {RB}, T1/T2 from 0.5 to 10')
T2r = np.linspace(2.0, 0.1, 20)
for x0 in [0.28, 0.56, 1.67]:
    g = x0 * p0['gamma_coh']
    rows = []
    for r in T2r:
        p = params_lt(RB, T2_ratio=r)
        d, c = run(p, g)
        rows.append((g / p['gamma_coh'], d, c))
    rows = np.array(rows)
    out[f'C_{x0}'] = rows
    s, a = fit(rows[:, 0], rows[:, 1], rows[:, 0] < 0.3)
    log(f'  x0 = {x0}: dP {rows[0,1]:.4f} -> {rows[-1,1]:.5f},  x {rows[0,0]:.3f} -> '
        f'{rows[-1,0]:.4f},  slope in x (x<0.3) {s:.2f},  '
        f'ratio to coupling curve at end {rows[-1,1]/at(X, out[f"A_{RB}_dP"], rows[-1,0]):.2f}')

# ---------------- D: validity map thresholds, long-lived TLS ----------------
log()
log(f'D) validity-map thresholds over all runs with gamma_t/gamma_q = {RB}')
xs = np.concatenate([X, xB] + [out[f'C_{x0}'][:, 0] for x0 in [0.28, 0.56, 1.67]])
ys = np.concatenate([out[f'A_{RB}_dP'], dPB] + [out[f'C_{x0}'][:, 1] for x0 in [0.28, 0.56, 1.67]])
for thr in [0.01, 0.05]:
    log(f'  dP < {thr}: largest x with dP < thr = {xs[ys < thr].max():.3f};  '
        f'smallest x with dP >= thr = {xs[ys >= thr].min():.3f}')
xBm = (xB > X.min()) & (xB < X.max())
log(f'  detuning / coupling curve at same x: up to '
    f'{max(dPB[xBm] / np.array([at(X, out[f"A_{RB}_dP"], v) for v in xB[xBm]])):.1f}x')

np.savez(f'{DATA}/check_long_lived.npz', **out)
open(f'{DATA}/check_long_lived_log.txt', 'w').write('\n'.join(LOG) + '\n')
log('done')
