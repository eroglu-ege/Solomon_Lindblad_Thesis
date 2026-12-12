"""
fig4_dephasing.py -- Sec. 4.4: dependence on pure dephasing.

T2/T1 (thermal T1, same ratio for qubit and TLS) is swept for several fixed
couplings; shorter T2 means larger gamma_coh and should restore Solomon.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import style, params, compare, FIGS, DATA, GAMMA_T

style()
g_over_gt = [0.1, 0.22, 0.5, 0.86, 1.0, 1.95, 3.0]
T2_ratio = np.linspace(0.1, 2.0, 30)
dP = np.zeros((len(g_over_gt), len(T2_ratio)))
Cm = np.zeros_like(dP)
x = np.zeros_like(dP)            # g / gamma_coh at each point
for i, r_g in enumerate(g_over_gt):
    g = r_g * GAMMA_T
    for j, T2r in enumerate(T2_ratio):
        p = params(T2_ratio=T2r)
        r = compare(p, g, t_end=1200, n_steps=1200)
        dP[i, j], Cm[i, j] = r['deltaP'], r['C_max']
        x[i, j] = g / p['gamma_coh']
np.savez(f'{DATA}/fig4_dephasing.npz', g_over_gamma_t=g_over_gt, T2_ratio=T2_ratio,
         deltaP=dP, C_max=Cm, g_over_gamma_coh=x)

cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(g_over_gt)))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for i, r_g in enumerate(g_over_gt):
    lab = rf'$g/\gamma_{{\rm coh}}^{{(0)}}={x[i, -1]:.2f}$'
    axes[0].semilogy(T2_ratio, dP[i], 'o-', ms=2.5, color=cols[i], label=lab)
    axes[1].plot(T2_ratio, Cm[i], 'o-', ms=2.5, color=cols[i], label=lab)
axes[0].set_ylabel(r'population error $\delta P$')
axes[1].set_ylabel(r'peak coherence $C_{\max}$')
for ax, tag in zip(axes, '(a) (b)'.split()):
    ax.set_xlabel(r'$T_2/T_1$')
    ax.set_title(tag, fontsize=9.5, loc='left')
axes[1].legend(fontsize=7, loc='upper left')
fig.tight_layout()
fig.savefig(f'{FIGS}/fig4_dephasing.pdf')

print('g/gamma_coh^(0) is the value without pure dephasing (T2 = 2 T1)')
for i, r_g in enumerate(g_over_gt):
    print(f'  g/gamma_t = {r_g:4.2f} (g/gamma_coh^(0) = {x[i,-1]:.2f}): '
          f'dP {dP[i,-1]:.4f} (T2=2T1) -> {dP[i,0]:.4f} (T2=0.1T1);  '
          f'C_max {Cm[i,-1]:.3f} -> {Cm[i,0]:.3f}')
