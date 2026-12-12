"""
check_convergence.py -- are the smallest population errors numerically converged?

The smallest delta_P in the Chapter-4 sweeps is ~1e-5, the same size as the
closed-system validation error of mesolve (1.3e-5). Here the runs with the
smallest delta_P are repeated with much tighter mesolve tolerances
(atol = 1e-12, rtol = 1e-10) and compared with the default settings used in
all thesis runs. Cited in Sec. 3.1 and 3.5.

Output: data/check_convergence_log.txt
Run:    cd analysis && python3 check_convergence.py
"""
import qutip as qt
import common
from common import params, compare, DATA

LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


_mesolve = qt.mesolve


def _tight(*args, **kwargs):
    opts = dict(kwargs.get('options') or {})
    opts.update(atol=1e-12, rtol=1e-10, nsteps=10**6)
    kwargs['options'] = opts
    return _mesolve(*args, **kwargs)


def both(p, g, t_end, n):
    qt.mesolve = _mesolve
    a = compare(p, g, t_end, n)['deltaP']
    qt.mesolve = _tight
    b = compare(p, g, t_end, n)['deltaP']
    qt.mesolve = _mesolve
    return a, b


log('delta_P with default mesolve settings vs atol=1e-12, rtol=1e-10')
p = params()
gc = p['gamma_coh']
for x in [0.0056, 0.02, 0.1, 0.3]:          # same t_end / grid as fig2_coupling
    a, b = both(p, x * gc, 800, 1600)
    log(f'  coupling, g/gamma_coh = {x:<6}: {a:.4e}  tight {b:.4e}  rel. diff {abs(a-b)/b:.1e}')

# strongest dephasing, weakest coupling of fig4_dephasing (smallest delta_P there)
p = params(T2_ratio=0.1)
a, b = both(p, 0.1 * common.GAMMA_T, 1200, 1200)
log(f'  dephasing, T2/T1 = 0.1, g/gamma_t = 0.1: {a:.4e}  tight {b:.4e}  '
    f'rel. diff {abs(a-b)/b:.1e}')

open(f'{DATA}/check_convergence_log.txt', 'w').write('\n'.join(LOG) + '\n')
