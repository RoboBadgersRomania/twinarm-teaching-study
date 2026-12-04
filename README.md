# twinarm-teaching-study

Materials for a user study on teaching a low-cost wireless leader–follower arm: the system as used in the study,
and later the analysis scripts and the anonymised data.

## system/

The follower's firmware and the desktop app, copied from
[RoboBadgersRomania/TwinArm](https://github.com/RoboBadgersRomania/TwinArm) at commit `8499dae`; every change made
for the study since then is in this repository's history.

| Folder | What |
|---|---|
| `system/firmware/motorcontroller/` | Teensy 4.1 follower: CAN joints, recorder, replay with MPC |
| `system/app/` | desktop app (pygame) and its simulator, `sim.py` |

**License.** `system/` is under the BadgerLabs Proprietary License in `system/LICENSE`, not under this repository's
Apache-2.0 license, which covers everything else.

**Build.** Firmware: `arduino-cli compile --fqbn teensy:avr:teensy41 system/firmware/motorcontroller` (Teensyduino
core). App: `pip install -r system/app/requirements.txt`, then `python system/app/main.py`; without the arm, start
`python system/app/sim.py` first and connect to `127.0.0.1:4210`.

The app's settings, step tests and session logs stay on the machine (see `.gitignore`); study logs contain
participant codes only, never names.

## scripts/

The analysis, from the raw files to the tests. `pip install -r requirements.txt` (Python 3.14), then from `scripts/`:

| Script | From | To |
|---|---|---|
| `parse_study.py` (S2) | `data/raw/study/`: the Study tab's events and programs, session logs, transcribed forms | `data/study/`: trials, conditions, participants |
| `camera_measure.py` (S3) | ChArUco and board photos (`calibrate`, `measure`, `validate`, `live`) | object positions and placement errors, mm |
| `latency_video.py` (S4) | a 240 fps video of both arms | master-to-follower latency per move |
| `energy.py` (S5) | `data/raw/runs/`: the replays' run logs from the SD card | `data/system/`: per run and per cell; regression, tests |
| `stats.py` (S6) | `data/study/` | `results/`: the study's tests, as planned |
| `make_synthetic.py` (S1) | nothing | `data/synthetic/`: made-up data in the same formats, with its truth |
| `selftest.py` | S1 in a temporary folder | S2-S6 run on it and checked against the truth |

Synthetic files are named `SYNTHETIC_…`, carry a `synthetic` column and go to `data/synthetic/`; the scripts refuse to
mix them with real files. They exist to test the scripts and are never results. Raw and derived data stay out of git
(see `.gitignore`).
