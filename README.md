# Simulating Long-Lived TLS–Qubit Interactions: Validity of the Solomon Rate Equations

Code and data for the bachelor's thesis of Ege Eroğlu (KIT, IQMT, 2026).

The thesis compares the Solomon rate equations with the full Lindblad master equation
for a qubit coupled to one two-level-system (TLS) defect, and determines how strictly
the validity condition g ≪ √(Δ² + γ_coh²) has to hold.

## Structure

```
simulations/
  qubit_tls/hamiltonian.py   RWA Hamiltonian, operators, initial states
  qubit_tls/lindblad.py      Lindblad model (QuTiP mesolve, 4x4 density matrix)
  qubit_tls/solomon.py       Solomon rate equations (SciPy solve_ivp, RK45)
  utils/physics.py           thermal occupation, T1/T2 <-> rates, gamma_coh, Gamma
  utils/io.py                saving helpers
analysis/
  common.py                  shared parameters; compare() returns delta_P and C_max
  fig0_validation.py         Fig. 3.1 (validation)
  fig1_time_traces.py        data for Fig. 4.1
  fig2_coupling.py           data for Fig. 4.2
  fig3_detuning.py           data for Fig. 4.3
  fig4_dephasing.py          data for Fig. 4.4
  ch4_figures.py             Figs. 4.1-4.6 from the saved data
  check_long_lived.py        robustness: TLS 10-1000x longer-lived than the qubit
  check_convergence.py       robustness: tighter mesolve tolerances
  check_nth.py               robustness: n_th = 0 vs 0.1
  check_detuned_oscillation.py  supports Sec. 4.3
  check_scaling_estimate.py  leading-order error estimate vs Lindblad (App. B)
  check_thresholds.py        x at which delta_P reaches 1 % and 5 % (Secs. 4.5, 5.2)
  run_all.sh                 runs everything
data/                        results (.npz) and logs of the key numbers
figures/                     figures as used in the thesis
```

## Running

```zsh
pip install -r requirements.txt
cd analysis
./run_all.sh
```

All quantities are in dimensionless units (hbar = 1); see Sec. 3.2 and Table 3.1 of
the thesis for the default parameters.
