"""
fig0_validation.py -- Sec. 3.5.

(a) Closed system: numerical Lindblad (all rates zero) vs Eq. (closed).
(b) Check that the full l1-coherence equals 2|c| (Eq. cl1).
(c) Weak-coupling limit: Lindblad and Solomon agree.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (style, params, compare, l1_full, lindblad_evolve, FIGS, DATA,
                    C_L, C_S)

style()

# (a) closed system
cases = [(0.0, 0.05), (0.05, 0.05), (0.1, 0.02)]   # (Delta, g)
t = np.linspace(0, 300, 3000)
max_err = 0.0
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
ax = axes[0]
for (D, g), ls in zip(cases, ['-', '--', ':']):
    r = lindblad_evolve(wq=1.0, wt=1.0 - D, g=g, gamma_q=0.0, gamma_t=0.0,
                        t_end=t[-1], n_steps=len(t))
    Om = np.sqrt(D**2 + 4 * g**2)
    Pt = 4 * g**2 / Om**2 * np.sin(Om * r['t'] / 2)**2
    err = np.max(np.abs(r['P_e_t'] - Pt))
    max_err = max(max_err, err)
    ax.plot(r['t'], Pt, color='0.6', lw=3, alpha=0.6)
    ax.plot(r['t'], r['P_e_t'], ls, color=C_L, lw=1.2,
            label=rf'$\Delta={D}$, $g={g}$')
ax.set_xlabel('time')
ax.set_ylabel(r'TLS population $P_t$')
ax.set_title('(a) closed system: numerics (blue) vs Eq. (closed) (grey)', fontsize=9)
ax.legend(loc='upper right')

# (b)+(c) open system, weak coupling
p = params()
g_weak = 0.05 * p['gamma_coh']
r = compare(p, g_weak, t_end=800, n_steps=800)
l1 = np.array([l1_full(s) for s in r['states']])
l1_err = float(np.max(np.abs(l1 - r['C_l1'])))
ax = axes[1]
ax.plot(r['t'], r['Pq_L'], color=C_L, label='Lindblad')
ax.plot(r['t'], r['Pq_S'], '--', color=C_S, label='Solomon')
ax.set_xlabel('time')
ax.set_ylabel(r'qubit population $P_q$')
ax.set_title(rf'(b) weak coupling, $g/\gamma_{{coh}}=0.05$: $\delta P={r["deltaP"]:.1e}$',
             fontsize=9)
ax.legend()
fig.tight_layout()
fig.savefig(f'{FIGS}/fig0_validation.pdf')

np.savez(f'{DATA}/fig0_validation.npz', closed_max_err=max_err, l1_err=l1_err,
         weak_deltaP=r['deltaP'])
print(f'closed system: max |P_num - P_analytic| = {max_err:.2e}')
print(f'full l1-coherence vs 2|c|: max difference = {l1_err:.2e}')
print(f'weak coupling g/gamma_coh = 0.05: delta_P = {r["deltaP"]:.2e}')
