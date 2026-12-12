"""
ch4_figures.py -- simplified figures for Chapter 4 (one message per figure).

Reads the saved data of fig1-fig4 (data/*.npz); no new simulations.
Run fig1-fig4 (or run_all.sh) first.

  ch4_1_time_traces.pdf  qubit population in time, weak vs strong coupling
  ch4_2_coupling.pdf     delta_P and C_max vs g/gamma_coh (one panel)
  ch4_3_detuning.pdf     delta_P and C_max vs Delta/gamma_coh (one panel)
  ch4_4_dephasing.pdf    delta_P vs T2/T1 for three couplings (one panel)
  ch4_5_validity_map.pdf delta_P of all runs vs g/sqrt(Delta^2+gamma_coh^2)
  ch4_5b_coherence_map.pdf C_max of all runs vs the same axis
"""
import numpy as np
import matplotlib.pyplot as plt
from common import style, FIGS, DATA, C_L, C_S, C_COH

style()
W1 = (4.0, 2.9)          # single-panel size (inches)

# ---------- 4.1 time traces ----------
d = np.load(f'{DATA}/fig1_time_traces.npz')
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, name, title in [(axes[0], 'weak', r'(a) weak coupling, $g/\gamma_{\rm coh}=0.3$'),
                        (axes[1], 'strong', r'(b) strong coupling, $g/\gamma_{\rm coh}=11$')]:
    ax.plot(d[f'{name}_t'], d[f'{name}_Pq_L'], color=C_L, label='Lindblad')
    ax.plot(d[f'{name}_t'], d[f'{name}_Pq_S'], '--', color=C_S, label='Solomon')
    ax.set_title(title, fontsize=9.5, loc='left')
    ax.set_xlabel('time')
axes[0].set_ylabel(r'qubit population $P_q$')
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(f'{FIGS}/ch4_1_time_traces.pdf')
plt.close(fig)

# ---------- 4.2 coupling ----------
d = np.load(f'{DATA}/fig2_coupling.npz')
x = d['g_over_gamma_coh']
fig, ax = plt.subplots(figsize=W1)
ax.loglog(x, d['C_max'], color=C_COH, label=r'peak coherence $C_{\max}$')
ax.loglog(x, d['deltaP'], color=C_L, label=r'population error $\delta P$')
xs = x[x < 0.3]
ax.loglog(xs, 3 * 0.65 * xs, ':', color='0.45', lw=1)          # guides, offset x3
ax.loglog(xs, 3 * 0.38 * xs**2, ':', color='0.45', lw=1)
ax.text(xs[2], 3 * 0.65 * xs[2] * 1.5, r'$\propto g$', fontsize=8.5, color='0.3')
ax.text(xs[2], 3 * 0.38 * xs[2]**2 * 1.8, r'$\propto g^2$', fontsize=8.5, color='0.3')
ax.axvline(1, color='0.6', lw=0.8, ls='--')
ax.set_xlabel(r'$g/\gamma_{\rm coh}$')
ax.set_ylim(1e-5, 2)
ax.legend(frameon=False, loc='lower right')
fig.tight_layout()
fig.savefig(f'{FIGS}/ch4_2_coupling.pdf')
plt.close(fig)

# ---------- 4.3 detuning ----------
d = np.load(f'{DATA}/fig3_detuning.npz')
gc = float(d['gamma_coh'])
x = d['Delta'] / gc
fig, ax = plt.subplots(figsize=W1)
ax.loglog(x, d['C_max'], color=C_COH, label=r'peak coherence $C_{\max}$')
ax.loglog(x, d['deltaP'], color=C_L, label=r'population error $\delta P$')
ax.axvline(float(d['g']) / gc, color='0.6', lw=0.8, ls='--')
ax.text(float(d['g']) / gc * 1.1, 1.3, r'$\Delta = g$', fontsize=8.5, color='0.35')
G = float(d['g']) / gc                                         # g/gamma_coh (fixed)
xs = x[x > 30]
ax.loglog(xs, 2 * 3.8 * (G / xs), ':', color='0.45', lw=1)      # guides, offset x2
ax.loglog(xs, 2 * 3.7 * (G / xs)**2, ':', color='0.45', lw=1)   # (fits: 3.8 g/D, 3.7 (g/D)^2)
ax.text(xs.min() * 0.97, 2 * 3.8 * G / xs.min(), r'$\propto \Delta^{-1}$', fontsize=8.5,
        color='0.3', ha='right', va='center')
ax.text(xs.min() * 0.97, 2 * 3.7 * (G / xs.min())**2, r'$\propto \Delta^{-2}$', fontsize=8.5,
        color='0.3', ha='right', va='center')
ax.set_xlabel(r'$\Delta/\gamma_{\rm coh}$')
ax.set_title(rf'$g/\gamma_{{\rm coh}} = {float(d["g"])/gc:.1f}$', fontsize=9.5, loc='left')
ax.set_ylim(5e-3, 2)
ax.legend(frameon=False, loc='lower left')
fig.tight_layout()
fig.savefig(f'{FIGS}/ch4_3_detuning.pdf')
plt.close(fig)

# ---------- 4.4 dephasing ----------
d = np.load(f'{DATA}/fig4_dephasing.npz')
T2r = d['T2_ratio']
pick = list(range(len(d['g_over_gamma_t'])))   # all seven couplings
cols = plt.cm.Blues(np.linspace(0.35, 1.0, len(pick)))
fig, ax = plt.subplots(figsize=(5.0, 2.9))
for i, c in zip(pick, cols):
    ax.loglog(1 / T2r, d['deltaP'][i], color=c,
                label=f'{d["g_over_gamma_coh"][i, -1]:.2f}')
ax.set_xlabel(r'dephasing strength $T_1/T_2$')
ax.axvline(0.5, color='0.6', lw=0.8, ls='--')
ax.text(0.55, 0.6, 'no pure dephasing', fontsize=8, color='0.35', va='center')
ax.set_ylabel(r'population error $\delta P$')
ax.set_ylim(1e-5, 1.2)
ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5),
          title=r'$g/\gamma_{\rm coh}^{(0)}$', fontsize=8, title_fontsize=8.5)
fig.tight_layout()
fig.savefig(f'{FIGS}/ch4_4_dephasing.pdf')
plt.close(fig)

# ---------- 4.5 validity map ----------
c = np.load(f'{DATA}/fig2_coupling.npz')
dt = np.load(f'{DATA}/fig3_detuning.npz')
f = np.load(f'{DATA}/fig4_dephasing.npz')
fig, ax = plt.subplots(figsize=W1)
ax.loglog(c['g_over_gamma_coh'], c['deltaP'], 'o', ms=3.5, mfc='none', color=C_L,
          label=r'coupling ($\Delta=0$)')
ax.loglog(f['g_over_gamma_coh'].ravel(), f['deltaP'].ravel(), '^', ms=3.5, mfc='none',
          color='#2a9d55', label=r'dephasing ($\Delta=0$)')
ax.loglog(dt['g_over_sqrt'], dt['deltaP'], 's', ms=3.5, mfc='none', color=C_S,
          label='detuning')
ax.axvline(1, color='0.6', lw=0.8, ls='--')
ax.set_xlabel(r'$g/\sqrt{\Delta^2+\gamma_{\rm coh}^2}$')
ax.set_ylabel(r'population error $\delta P$')
ax.set_ylim(1e-5, 1.2)
ax.legend(frameon=False, loc='lower right')
fig.tight_layout()
fig.savefig(f'{FIGS}/ch4_5_validity_map.pdf')
plt.close(fig)
# ---------- 4.5b coherence map ----------
# same runs as 4.5, peak coherence instead of population error: at the same
# g/sqrt(Delta^2+gamma_coh^2), detuned runs keep several times more coherence
fig, ax = plt.subplots(figsize=W1)
ax.loglog(c['g_over_gamma_coh'], c['C_max'], 'o', ms=3.5, mfc='none', color=C_L,
          label=r'coupling ($\Delta=0$)')
ax.loglog(f['g_over_gamma_coh'].ravel(), f['C_max'].ravel(), '^', ms=3.5, mfc='none',
          color='#2a9d55', label=r'dephasing ($\Delta=0$)')
ax.loglog(dt['g_over_sqrt'], dt['C_max'], 's', ms=3.5, mfc='none', color=C_S,
          label='detuning')
ax.axvline(1, color='0.6', lw=0.8, ls='--')
ax.set_xlabel(r'$g/\sqrt{\Delta^2+\gamma_{\rm coh}^2}$')
ax.set_ylabel(r'peak coherence $C_{\max}$')
ax.set_ylim(1e-3, 1.5)
ax.legend(frameon=False, loc='lower right')
fig.tight_layout()
fig.savefig(f'{FIGS}/ch4_5b_coherence_map.pdf')
plt.close(fig)

print('written: ch4_1 ... ch4_5b in figures/')
