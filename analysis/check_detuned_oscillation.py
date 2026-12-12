"""
check_detuned_oscillation.py -- where does the largest deviation occur off resonance?

Supports Sec. 4.3: for g/gamma_coh = 5.6 and g/Delta = 0.1, 0.05 the largest
|P_q^L - P_q^S| should occur after half an oscillation period T = 2 pi / Omega,
with a size close to the amplitude 4 g^2 / Omega^2 of Eq. (closed).

Output: data/check_detuned_oscillation_log.txt
Run:    cd analysis && python3 check_detuned_oscillation.py
"""
import numpy as np
from common import params, compare, DATA

LOG = []
p0 = params()
gc = p0['gamma_coh']
g = 5.6 * gc
for gD in [0.1, 0.05]:
    D = g / gD
    p = params(Delta=D)
    Om = np.sqrt(D**2 + 4 * g**2)
    r = compare(p, g, 300, int(40 * 300 * Om / (2 * np.pi)))
    d = np.abs(r['Pq_L'] - r['Pq_S'])
    i = int(np.argmax(d))
    LOG.append(f'g/Delta = {gD}: max deviation {d[i]:.4f} at t = {r["t"][i]:.2f};  '
               f'period T = {2*np.pi/Om:.2f} (T/2 = {np.pi/Om:.2f});  '
               f'amplitude 4g^2/Omega^2 = {4*g**2/Om**2:.4f}')
for line in LOG:
    print(line)
open(f'{DATA}/check_detuned_oscillation_log.txt', 'w').write('\n'.join(LOG) + '\n')
