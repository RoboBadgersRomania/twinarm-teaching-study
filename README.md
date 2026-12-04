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
