"""
fig1_time_traces.py -- Sec. 4.1: the two regimes in time.

Weak coupling (g/gamma_coh = 0.3): Solomon follows Lindblad.
Strong coupling (g/gamma_coh ~ 11, g/gamma_t = 20): Lindblad shows vacuum Rabi
oscillations that Solomon cannot produce.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import style, params, compare, FIGS, DATA, C_L, C_S, C_COH, GAMMA_T

style()
p = params()
gc = p['gamma_coh']
runs = {
    'weak':   dict(g=0.3 * gc,      t_end=800,  n_steps=1600),
    'strong': dict(g=20 * GAMMA_T,  t_end=600,  n_steps=3000),
}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex='col',
                         gridspec_kw={'height_ratios': [2, 1]})
out = {}
for col, (name, kw) in enumerate(runs.items()):
    r = compare(p, kw['g'], kw['t_end'], kw['n_steps'])
    out[name] = r
    ax = axes[0, col]
    ax.plot(r['t'], r['Pq_L'], color=C_L, label=r'$P_q$ Lindblad')
    ax.plot(r['t'], r['Pq_S'], '--', color=C_S, label=r'$P_q$ Solomon')
    ax.plot(r['t'], r['Pt_L'], color=C_L, alpha=0.45, lw=1.1, label=r'$P_t$ Lindblad')
    ax.plot(r['t'], r['Pt_S'], '--', color=C_S, alpha=0.6, lw=1.1, label=r'$P_t$ Solomon')
    ax.set_title(rf'({"ab"[col]}) $g/\gamma_{{\rm coh}} = {kw["g"]/gc:.1f}$:  '
                 rf'$\delta P = {r["deltaP"]:.3f}$', fontsize=9.5)
    ax.set_ylabel('population')
    ax.set_ylim(-0.02, 1.02)
    if col == 0:
        ax.legend(loc='upper right', ncol=1)
    ax = axes[1, col]
    ax.plot(r['t'], r['C_l1'], color=C_COH)
    ax.set_ylabel(r'$C_{l_1}$ (Lindblad)')
    ax.set_xlabel('time')
fig.tight_layout()
fig.savefig(f'{FIGS}/fig1_time_traces.pdf')
for name, r in out.items():
    print(f'{name:6s}: g/gamma_coh = {runs[name]["g"]/gc:.2f}, '
          f'delta_P = {r["deltaP"]:.4f}, C_max = {r["C_max"]:.3f}')
np.savez(f'{DATA}/fig1_time_traces.npz',
         **{f'{n}_{k}': v for n, r in out.items() for k, v in r.items() if k != 'states'})
