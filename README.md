# Rover Fault Detection

Unsupervised anomaly detection on rover telemetry.


Detect drivetrain, power, sensor and bus faults in four-wheel rover telemetry
using models fitted on **healthy driving only** — no labelled failures required
at training time, which is the situation you are actually in when you own a
rover and not a fault database.

Six fault modes, four detectors, and an evaluation that reports **how fast**
each fault is caught rather than only whether it is caught at all.

[![CI](https://github.com/Ashok-Kumar17/rover-fault-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashok-Kumar17/rover-fault-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Read this first: the data is simulated

Results below are measured on telemetry from the **physics-based simulator in
this repository**, not on logs from a real vehicle.

That is a deliberate design decision, not a shortcut. Measuring detection
*latency* and *per-fault-mode recall* requires knowing exactly which sample a
fault started on, and real rover logs essentially never carry frame-accurate
fault annotations. Simulating is what makes the evaluation possible at all.

The trade-off is real and worth stating plainly: a simulator can only contain
the failure modes its author thought to model, so these numbers are an upper
bound on how a detector would do against the messier failures of real hardware.
`rtad/ingest.py` exists to make swapping in real logs a small job — see
[Using real logs](#using-real-logs).

---

## Results

Held-out test run: 120 minutes of driving, 59 injected faults, 9.7% of scorable
windows anomalous. Detectors were fitted on 40 minutes of fault-free telemetry
and thresholded on a *separate* 20-minute fault-free run, so no fault
influenced either fitting or calibration.

| detector | PR-AUC | ROC-AUC | precision | recall | F1 | event recall | median latency |
|---|---|---|---|---|---|---|---|
| **physics_rules** | **0.790** | **0.944** | 0.625 | 0.790 | **0.698** | **0.898** | **0.48 s** |
| pca_residual | 0.673 | 0.922 | 0.644 | 0.555 | 0.596 | 0.695 | 0.46 s |
| mlp_autoencoder | 0.598 | 0.925 | 0.690 | 0.253 | 0.371 | 0.322 | 0.96 s |
| isolation_forest | 0.276 | 0.753 | 0.495 | 0.089 | 0.151 | 0.237 | 2.01 s |

*Event recall* is the fraction of the 59 injected faults caught at all;
*latency* is the median time from fault onset to first alarm.

### Event recall by fault mode

| detector | brownout | comms dropout | encoder dropout | IMU bias drift | motor stall | wheel slip |
|---|---|---|---|---|---|---|
| physics_rules | 1.00 | 1.00 | 0.86 | 0.67 | 1.00 | 0.90 |
| pca_residual | 0.53 | 1.00 | 0.86 | 0.25 | 1.00 | 0.90 |
| mlp_autoencoder | 0.13 | 1.00 | 0.00 | 0.08 | 1.00 | 0.10 |
| isolation_forest | 0.13 | 0.00 | 0.00 | 0.17 | 1.00 | 0.20 |

![Precision-recall curves](results/pr_curves.png)
![Event recall by fault mode](results/per_mode_recall.png)

### What the numbers say

**Hand-written physics rules beat every learned model here.** Eleven
thresholds on engineered residuals outperform an Isolation Forest and a neural
autoencoder on the same features, and catch 90% of faults within half a second.
That is a genuine result, not a failed experiment: when you can write down the
physics, the physics is hard to beat, and a learned model that cannot clear
that bar has not earned its place on a flight computer.

**The learned models are not useless — they are differently useful.** PCA
residual needs no hand-specified rules at all and still reaches 0.70 event
recall, which matters for failure modes nobody thought to write a rule for.
Isolation Forest struggles because it treats all 160 features as equally
informative, and a fault that moves three of them looks, to a random split,
much like healthy driving.

**Slow faults are the hard ones.** IMU bias drift is the worst mode for every
detector (0.67 at best). A gyro bias ramping at 0.055 rad/s² is smaller than
the yaw residual's normal swing during a turn for the first several seconds —
it only becomes visible once the *windowed mean* has had time to average the
turn transients away. Faults with an instantaneous electrical or kinematic
signature (stall, brownout, dropout) are caught essentially immediately.

**The honest weak spot: false alarms.** Thresholds are calibrated for a 1%
false-alarm budget on held-out nominal data, but the physics detector runs at
roughly 5% on the test run — about 366 nuisance alarms per hour of driving at a
0.5 s stride. The gap is calibration transfer: the calibration run simply does
not contain every manoeuvre the test run does. A deployment would need either a
persistence filter (*N* consecutive alarming windows before notifying) or a
calibration set covering far more of the operating envelope.

---

## How it works

```
telemetry  ->  sliding windows  ->  features  ->  detector  ->  alarm
 50 Hz          2 s / 0.5 s hop      160          fitted on      + latency
 23 channels                                      nominal only
```

**1. Signals** (`signals.py`) — 23 channels: per-wheel RPM, motor current and
temperature for four corners, plus bus voltage, IMU, GNSS speed, commanded
velocity and inter-frame arrival time.

**2. Simulator** (`simulator.py`) — a first-order drivetrain with per-wheel
slip, load-dependent current draw, a sagging power rail, thermal build-up, and
an IMU whose readings follow from commanded motion. Faults are injected by
perturbing *state*, so their downstream effects emerge from the dynamics: a
stalled motor pulls locked-rotor current **and** heats up; a slipping wheel
overspeeds **and** stops contributing ground speed.

**3. Features** (`features.py`) — each window is summarised by mean, std, min,
max and slope over every channel, plus physics residuals that encode the
drivetrain's internal consistency: wheel-vs-GNSS speed mismatch, gyro-vs-wheel
yaw residual, per-corner current imbalance, volts-per-amp, frame lateness. A
healthy rover sits near zero on all of them *regardless of what manoeuvre it is
doing*, which is what makes them useful to an unsupervised model.

**4. Detectors** (`models/`) — all share one interface: fit on nominal, emit a
score where higher is worse, calibrate a threshold to a false-alarm budget.

| model | idea |
|---|---|
| `PhysicsRuleDetector` | Robust z-scores on hand-picked residuals, each normalised by its own nominal tail |
| `PCAResidualDetector` | Healthy telemetry is low-rank; faults break the correlations and leave reconstruction error |
| `IsolationForestDetector` | Tree-based isolation over the full feature space |
| `MLPAutoencoderDetector` | Bottlenecked autoencoder trained to reconstruct nominal windows |

**5. Evaluation** (`evaluate.py`) — window-level ranking and operating-point
metrics, plus event-level recall and detection latency, broken down per fault
mode.

---

## Four bugs worth knowing about

These cost the most time, and each one changed the numbers materially. They are
documented because the debugging *is* the engineering.

**Fault after-effects were being scored as false alarms.** Motor temperature
decays with a ~22 s time constant and gyro bias over ~4 s, so windows *after* a
fault cleared were genuinely abnormal while carrying a nominal label. Every
detector was being punished for correctly noticing a still-hot motor. Fixed by
marking a recovery period as unscorable — and by switching the thermal rule
from absolute spread to **rate of change**, since a stall heats fast while
recovery cools slowly.

**One-sided rules missed half the fault space.** The rule detector originally
scored only residuals going *up*, so a brownout — a rail sagging *down* — was
invisible. Two-sided z-scores fixed it.

**Reconstruction error was being averaged into nothing.** PCA and the
autoencoder scored a window by mean error across all 160 features, so a fault
touching three of them vanished into the other 157. Normalising each feature's
residual by its own nominal scale and taking the max lifted PCA's event recall
from 0.58 to 0.70 and comms-dropout recall from 0.57 to 1.00.

**A scale floor keyed to the wrong quantity hid a 46-sigma fault.** The rule
detector floors each feature's scale to avoid dividing by zero on residuals
that are identically zero in healthy data. Keying that floor to the feature's
*absolute level* meant bus voltage (~47 V) got a 0.95 V floor, which shrank a
5 V brownout from 46 sigma to 5 and dropped brownout recall to zero. The floor
has to key off spread, never level.

---

## Quick start

Needs Python 3.10 to 3.13 (no GPU, no API keys, no data download: the simulator generates everything).

**Windows (PowerShell)**

```powershell
git clone https://github.com/Ashok-Kumar17/rover-fault-detection.git
cd rover-fault-detection
python -m venv venv
venv\Scripts\activate
python -m pip install -e ".[dev]"
```

**Linux / macOS**: the same, with `python3 -m venv venv` and `source venv/bin/activate`.

Then:

| Step | Command | What you should see |
|---|---|---|
| 1. Run the tests | `pytest` | `96 passed` |
| 2. Simulate a labelled log | `python -m rtad simulate --minutes 10 --out data/telemetry.csv` | the injected faults with start/end times, e.g. `encoder_dropout 87.9s -> 97.4s wheel=fr` |
| 3. Reproduce the results table | `python -m rtad evaluate --out results --figures` | the detector table and per-fault recall above, in about 30 s; PNG charts in `results/` |

`python -m rtad --help` lists every option (minutes of training data, false-alarm budget, seed).

### As a library

```python
from rtad import simulate, make_windows
from rtad.models import PhysicsRuleDetector

train, _ = simulate(duration_s=40 * 60, seed=1, fault_rate_per_min=0.0)
test, events = simulate(duration_s=30 * 60, seed=2)

detector = PhysicsRuleDetector().fit(make_windows(train).nominal_features())
detector.calibrate(make_windows(train).nominal_features(), false_alarm_rate=0.01)

windows = make_windows(test)
alarms = detector.predict(windows.features)
print(f"{alarms.sum()} alarming windows out of {len(windows)}")
```

---

## Using real logs

`rtad.ingest` maps a decoded CAN log onto the package schema and handles the
two things that always differ from simulated data — irregular timestamps and
missing labels:

```python
from rtad.ingest import load_csv, attach_labels

frame = load_csv(
    "rover_run_07.csv",
    column_map={"MotorSpeed_FL": "wheel_rpm_fl", "PackVoltage": "bus_voltage"},
)

# Optional: turn a test-campaign notebook into ground truth
frame = attach_labels(frame, [(312.0, 319.5, "wheel_slip")])
```

Channels are resampled onto a fixed grid with values held forward, which is how
a decoded CAN signal actually behaves between frames. Gaps longer than
`max_gap_s` are left as NaN rather than invented — a silent bus is evidence,
and filling it would erase the very dropout this package detects. Missing
channels raise `SchemaError` naming exactly which, because a silent partial
load produces features that look fine and mean nothing.

Detectors need no labels to fit or score; labels are only needed to compute
metrics.

---

## Project layout

```
src/rtad/
├── signals.py        channel schema and physical limits
├── simulator.py      rover dynamics + six injectable fault modes
├── features.py       windowing, physics residuals, validity masking
├── ingest.py         real-log adapter (resampling, schema mapping, labels)
├── evaluate.py       window, event and per-mode metrics
├── pipeline.py       train / calibrate / test experiment
├── plots.py          score traces, PR curves, per-mode recall
├── cli.py            python -m rtad
└── models/
    ├── base.py       detector interface + threshold calibration
    ├── classical.py  physics rules, Isolation Forest, PCA residual
    └── autoencoder.py MLP autoencoder
tests/                96 tests
```

## Known limitations

- **Simulated data.** See the note at the top.
- **False-alarm rate exceeds its budget** by roughly 5x on held-out data; a
  persistence filter would be the first thing to add.
- **No temporal model.** Windows are scored independently. An LSTM or temporal
  convolution over the window sequence should help most on slow drift, the
  weakest mode here.
- **Single operating environment.** One terrain profile, one rover
  configuration. Real deployments would need calibration per vehicle.

## License

MIT — see [LICENSE](LICENSE).
