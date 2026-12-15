"""
check_scaling_estimate.py -- leading-order estimate of the Solomon error (App. B).

At Delta = 0 the coherence obeys dc/dt = -gamma_coh c + i g D exactly, so
    c(t) = i g int_0^t exp(-gamma_coh (t-s)) D(s) ds .
The difference dP = P_q^L - P_q^S then follows, to leading order in g,
    d(dP)/dt = -gamma_1q dP + S(t),
    S(t) = 2 g^2 [ D(t)/gamma_coh - int_0^t exp(-gamma_coh (t-s)) D(s) ds ],
with D taken from the Solomon solution. This script compares that estimate with
the simulated difference for the weak-coupling time trace (g/gamma_coh = 0.3).

Output: data/check_scaling_estimate_log.txt
Run:    cd analysis && python3 check_scaling_estimate.py
"""
import numpy as np
from common import params, DATA

d = np.load(f'{DATA}/fig1_time_traces.npz')
p = params()
gc = p['gamma_coh']
g1q = p['gamma_q'] * (2 * p['n_th_q'] + 1)
x = 0.3
g = x * gc

t = d['weak_t']
dt = t[1] - t[0]
D = d['weak_Pq_S'] - d['weak_Pt_S']

conv = np.zeros_like(t)                      # int_0^t exp(-gc (t-s)) D(s) ds
for i in range(1, len(t)):
    conv[i] = conv[i - 1] * np.exp(-gc * dt) + D[i] * dt
S = 2 * g**2 * (D / gc - conv)
est = np.zeros_like(t)                       # d(dP)/dt = -g1q dP + S
for i in range(1, len(t)):
    est[i] = est[i - 1] + dt * (-g1q * est[i - 1] + S[i - 1])

act = d['weak_Pq_L'] - d['weak_Pq_S']
lines = [f'g/gamma_coh = {x}, gamma_1q/gamma_coh = {g1q/gc:.2f}, dt = {dt:.3f}',
         '     t   simulated   estimate']
for tt in [20, 50, 100, 200, 400, 800]:
    i = int(np.argmin(abs(t - tt)))
    lines.append(f'{t[i]:6.0f}   {act[i]:+.4f}    {est[i]:+.4f}')
lines.append(f'max: simulated {act.max():.4f} (t = {t[act.argmax()]:.0f}), '
             f'estimate {est.max():.4f} (t = {t[est.argmax()]:.0f})')
print('\n'.join(lines))
open(f'{DATA}/check_scaling_estimate_log.txt', 'w').write('\n'.join(lines) + '\n')
