# Experiment log

Every number in the README comes from `python -m rtad evaluate --out results --figures`
on the default configuration, seed `20260924`.

## Setup

| | |
|---|---|
| Training | 40 min, fault-free, 4797 nominal windows |
| Calibration | 20 min, fault-free, 2397 windows, 1% false-alarm budget |
| Test | 120 min, 59 injected faults |
| Windows | 2.0 s, 0.5 s stride, 160 features |
| Scorable test windows | 10 647 (9.7% anomalous); 3750 excluded as ambiguous |

Training, calibration and test are three **independent simulation runs** rather
than slices of one, so no overlapping window can straddle a split boundary.

## Ablations

Each row changes one thing against the final configuration.

### Residual aggregation for PCA and the autoencoder

Scoring a window by *mean* reconstruction error across all 160 features versus
normalising each feature's residual by its own nominal scale and taking the max.

| detector | aggregation | PR-AUC | F1 | event recall | comms dropout | brownout |
|---|---|---|---|---|---|---|
| pca_residual | rmse | 0.582 | 0.531 | 0.576 | 0.57 | 0.20 |
| pca_residual | **studentized_max** | **0.673** | **0.596** | **0.695** | **1.00** | **0.53** |
| mlp_autoencoder | rmse | 0.462 | 0.190 | 0.203 | 0.00 | 0.13 |
| mlp_autoencoder | **studentized_max** | **0.598** | **0.371** | **0.322** | **1.00** | 0.13 |

Studentizing wins clearly at full training size. Note that on a *small*
training set (~800 nominal windows) plain RMSE scores better on average
precision — the advantage of per-feature normalisation only appears once there
is enough nominal data to estimate each feature's residual scale reliably.
This is why the unit test asserts only that both aggregations work, rather than
asserting a winner that depends on the split.

### Post-fault recovery exclusion

How long after a fault clears the telemetry is treated as unscorable.

| recovery | scorable windows | % positive | physics PR-AUC | physics F1 | FA/hour |
|---|---|---|---|---|---|
| 35 s (default) | 2960 | 47% | 0.918 | 0.831 | 1021 |
| 45 s | 2487 | 55% | 0.956 | 0.870 | 670 |
| 60 s | 2019 | 68% | 0.986 | 0.904 | 45 |
| 90 s | 1640 | 84% | 0.992 | 0.815 | 0 |

*(Measured at the earlier `fault_rate_per_min=1.2` setting, which is why the
absolute numbers differ from the headline table.)*

Longer exclusion windows flatter every metric, because they progressively
remove the hardest negatives — windows where a motor is still warm from a stall
that has already ended. The default of 35 s is chosen to keep the test set
representative rather than to maximise the headline number: at 90 s the test
set is 84% positive and a PR-AUC of 0.992 mostly reflects the base rate.

## Interpretation

The ordering `physics_rules > pca_residual > mlp_autoencoder > isolation_forest`
held across every configuration tried. The gap between the rule baseline and
the learned models narrows as the recovery window lengthens — that is, the
learned models are disproportionately hurt by the hardest negatives, which is
consistent with them keying on slowly-varying state that a rule can be told to
ignore.
