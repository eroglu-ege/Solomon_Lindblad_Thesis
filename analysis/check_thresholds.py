"""Thresholds in x = g/sqrt(Delta^2 + gamma_coh^2) where delta_P reaches 1 % and 5 %.

Each sweep is a curve delta_P(x). For each curve the crossing of a level is found
by linear interpolation in log(x)-log(delta_P) between the two grid points around it.
- 'on resonance, no pure dephasing': the coupling sweep (fig2) alone.
- 'all runs': the smallest crossing over all curves (coupling sweep, detuning sweep,
  the 7 dephasing curves), i.e. below this x every simulated run stays below the level.
"""
import numpy as np
import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

LEVELS = (0.01, 0.05)


def crossing(x, dP, level):
    o = np.argsort(x)
    x, dP = np.asarray(x)[o], np.asarray(dP)[o]
    i = np.nonzero(dP >= level)[0]
    if len(i) == 0 or i[0] == 0:
        return np.nan
    k = i[0]
    lx = np.interp(np.log(level), np.log(dP[k-1:k+1]), np.log(x[k-1:k+1]))
    return float(np.exp(lx))


c = np.load(os.path.join(DATA, "fig2_coupling.npz"))
d = np.load(os.path.join(DATA, "fig3_detuning.npz"))
p = np.load(os.path.join(DATA, "fig4_dephasing.npz"))

curves = {"coupling (Delta=0, T1/T2=0.5)": (c["g_over_gamma_coh"], c["deltaP"]),
          "detuning": (d["g_over_sqrt"], d["deltaP"])}
for j, g0 in enumerate(p["g_over_gamma_coh"][:, -1]):  # g/gamma_coh^(0), as in the Fig. 4.4 legend
    curves[f"dephasing, g/gamma_coh^(0)={g0:.2f}"] = (p["g_over_gamma_coh"][j], p["deltaP"][j])

lines = []
for lev in LEVELS:
    lines.append(f"level delta_P = {lev:.0%}")
    xs = {}
    for name, (x, dP) in curves.items():
        xs[name] = crossing(x, dP, lev)
        lines.append(f"  {name:38s} x = {xs[name]:.3f}")
    name_min = min((n for n in xs if np.isfinite(xs[n])), key=xs.get)
    lines.append(f"  -> on resonance: {xs['coupling (Delta=0, T1/T2=0.5)']:.3f}")
    lines.append(f"  -> all runs (min): {xs[name_min]:.3f}  [{name_min}]")
out = "\n".join(lines)
print(out)
open(os.path.join(DATA, "check_thresholds_log.txt"), "w").write(out + "\n")
