#!/bin/zsh
# Regenerates all data (data/) and thesis figures (figures/) of the thesis.
# Run from inside analysis/.  The sweeps take about a minute; the checks a few minutes.
set -e
python fig0_validation.py
python fig1_time_traces.py
python fig2_coupling.py
python fig3_detuning.py
python fig4_dephasing.py
python ch4_figures.py
python check_long_lived.py
python check_convergence.py
python check_nth.py
python check_detuned_oscillation.py
python check_scaling_estimate.py
python check_thresholds.py
