"""
fig2_coupling.py -- Sec. 4.2: dependence on the coupling strength (Delta = 0).
"""
import numpy as np
import matplotlib.pyplot as plt
from common import style, params, compare, FIGS, DATA, C_L, C_COH, GAMMA_T

style()
p = params()
gc = p['gamma_coh']
g_over_gt = np.logspace(-2, np.log10(20), 40)
g_vals = g_over_gt * GAMMA_T
x = g_vals / gc
dP, Cm = [], []
for g in g_vals:
    # resolve the fastest oscillation (period 2*pi/(2g)) with >= 40 points
    t_end = 800
    n = int(max(800, 40 * t_end * 2 * g / (2 * np.pi)))
    r = compare(p, g, t_end, n)
    dP.append(r['deltaP']); Cm.append(r['C_max'])
dP, Cm = np.array(dP), np.array(Cm)
np.savez(f'{DATA}/fig2_coupling.npz', g=g_vals, g_over_gamma_t=g_over_gt,
         g_over_gamma_coh=x, gamma_coh=gc, deltaP=dP, C_max=Cm)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax = axes[0]
ax.loglog(x, dP, 'o-', ms=3, color=C_L)
ref = x < 0.3
k = np.polyfit(np.log(x[ref]), np.log(dP[ref]), 1)
ax.loglog(x[ref], np.exp(np.polyval(k, np.log(x[ref]))), ':', color='0.3',
          label=rf'slope {k[0]:.2f}')
ax.axvline(1, color='0.5', lw=0.8, ls='--')
ax.set_xlabel(r'$g/\gamma_{\rm coh}$')
ax.set_ylabel(r'population error $\delta P$')
ax.set_title('(a)', fontsize=9.5, loc='left')
ax.legend()
ax = axes[1]
ax.loglog(x, Cm, 'o-', ms=3, color=C_COH)
kc = np.polyfit(np.log(x[ref]), np.log(Cm[ref]), 1)
ax.loglog(x[ref], np.exp(np.polyval(kc, np.log(x[ref]))), ':', color='0.3',
          label=rf'slope {kc[0]:.2f}')
ax.legend()
ax.axvline(1, color='0.5', lw=0.8, ls='--')
ax.set_xlabel(r'$g/\gamma_{\rm coh}$')
ax.set_ylabel(r'peak coherence $C_{\max}$')
ax.set_title('(b)', fontsize=9.5, loc='left')
fig.tight_layout()
fig.savefig(f'{FIGS}/fig2_coupling.pdf')

print(f'gamma_coh = {gc:.4f};  small-g slopes: dP {k[0]:.2f}, C_max {kc[0]:.2f}')
for xv in [0.1, 0.3, 1, 3, 10]:
    i = np.argmin(abs(x - xv))
    print(f'  g/gamma_coh = {x[i]:.3f}:  dP = {dP[i]:.4f},  C_max = {Cm[i]:.3f}')
for thr in [0.01, 0.05]:
    i = np.argmax(dP > thr)
    print(f'  dP first exceeds {thr}: g/gamma_coh = {x[i]:.3f}')
for thr in [0.05, 0.1]:
    i = np.argmax(Cm > thr)
    print(f'  C_max first exceeds {thr}: g/gamma_coh = {x[i]:.3f}')
