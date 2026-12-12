"""
fig3_detuning.py -- Sec. 4.3: dependence on the detuning.

g is fixed in the strong-coupling regime (g/gamma_coh ~ 5.6, g/gamma_t = 10);
increasing the detuning restores the Solomon picture.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import style, params, compare, FIGS, DATA, C_L, C_COH, GAMMA_T

style()
g = 10 * GAMMA_T
g_over_D = np.logspace(np.log10(0.05), np.log10(2), 40)
D_vals = g / g_over_D
dP, Cm, gcs = [], [], []
for D in D_vals:
    p = params(Delta=D)
    t_end = 800
    Om = np.sqrt(D**2 + 4 * g**2)
    n = int(max(800, 40 * t_end * Om / (2 * np.pi)))
    r = compare(p, g, t_end, n)
    dP.append(r['deltaP']); Cm.append(r['C_max']); gcs.append(p['gamma_coh'])
dP, Cm, gc = np.array(dP), np.array(Cm), gcs[0]
x_val = g / np.sqrt(D_vals**2 + gc**2)          # left-hand side of Eq. (validity)
np.savez(f'{DATA}/fig3_detuning.npz', g=g, Delta=D_vals, g_over_Delta=g_over_D,
         gamma_coh=gc, g_over_sqrt=x_val, deltaP=dP, C_max=Cm)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, y, c, lab, tag in [(axes[0], dP, C_L, r'population error $\delta P$', '(a)'),
                           (axes[1], Cm, C_COH, r'peak coherence $C_{\max}$', '(b)')]:
    ax.loglog(D_vals / gc, y, 'o-', ms=3, color=c)
    ax.axvline(g / gc, color='0.5', lw=0.8, ls='--')
    ax.set_xlabel(r'$\Delta/\gamma_{\rm coh}$')
    ax.set_ylabel(lab)
    ax.set_title(tag + rf'  $g/\gamma_{{\rm coh}} = {g/gc:.1f}$', fontsize=9.5, loc='left')
fig.tight_layout()
fig.savefig(f'{FIGS}/fig3_detuning.pdf')

print(f'g = {g}, g/gamma_coh = {g/gc:.2f}; dashed line at Delta = g')
for gd in [2, 1, 0.5, 0.2, 0.1, 0.05]:
    i = np.argmin(abs(g_over_D - gd))
    print(f'  g/Delta = {g_over_D[i]:.3f} (Delta/gamma_coh = {D_vals[i]/gc:6.1f}): '
          f'dP = {dP[i]:.4f}, C_max = {Cm[i]:.3f}')
