# Experiments

`run_matched_comparison.py` is the experiment behind the main README. It shares `settings.py` with the forward runs below.

The other scripts are the earlier, exploratory phases. Each is a single run with one seed, so read its output as a check of the code, not as evidence.

| Script | What it does |
|---|---|
| `run_phase3.py` | Writes the self-training texts D0 to D10, without the cutoff |
| `run_phase35.py` | Measures how far those texts are from the original |
| `run_phase36.py` | Repeats self-training with the cutoff and measures it |
| `run_phase4_warmstart.py` | Adds clean text to the contaminated model instead of starting again |
| `run_recovery_control.py` | Measures the divergence of a clean model's own sample |
| `run_recovery_threshold.py` | Retrains after 1 to 10 contaminated iterations |
| `run_recovery_depth_sweep.py` | Retrains with more and more clean text |
| `run_phase5_*.py` | Diagnostics, risk thresholds and alerts |
| `run_phase6_iteration_boundary.py` | Finds the iteration at which the risk level changes |

`plot_matched_comparison.py` draws both figures of the main README.
