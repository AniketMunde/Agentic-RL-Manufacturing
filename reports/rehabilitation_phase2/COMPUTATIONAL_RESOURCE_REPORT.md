# Computational resource report

| Seed | Collected | Training wall(s) | Training CPU(s) | Run wall incl.validation(s) | Process peak(MiB) | Transitions/training second |
| --- | --- | --- | --- | --- | --- | --- |
| 101 | 24576 | 14.951 | 14.719 | 20.252 | 281.230 | 1643.803 |
| 202 | 24576 | 15.270 | 15.109 | 18.507 | 287.195 | 1609.397 |
| 303 | 24576 | 14.865 | 14.672 | 18.819 | 293.172 | 1653.319 |

Actual learning interactions:73,728 total, not the nominal25,000 rounded upward.
Every seed uses24,576=48 complete512-transition rollouts. No resumed historical
training or unrecorded learning run occurred. Stage2 allocation122,880 remained
unused;196,608 was a conditional maximum, never a claimed actual expenditure.
The global authorization ceiling200,000 was respected and this protocol is closed.

Measured campaign wall:57.725s, including construction,
validation and saving. Pure learning wall:45.086s;
learning CPU:44.500s. Corrected baseline
wall:44.793s. Test, preparation, report and interactive-browser
time are separate and not included in campaign timing. The superseded pre-freeze
baseline consumed additional evaluation-only compute, no learning transitions.

Peak Windows process working set:293.17MiB.
This is a cumulative process high-water mark, not independently reset per seed; do
not sum the three peaks. Limits600s/run,1800s/campaign and2GB were not approached.
Torch CPU, one compute/inter-op thread, deterministic algorithms, supported existing
Python3.10.11/Torch2.3.1+cpu stack. No GPU, cloud service, package installation or
upgrade was used. The dependency lock hash is
`66d81e8b17df88d8a32c4ea409b1011e32bd5d788f5e0aa9aaeb72ac79e7d8f1`. Checkpoint manifests record OS/hardware.

No full five-stage training cost has been measured. Extrapolation from this tiny
empty-grid case to dynamic6x6 tasks would be speculative. The bounded result supports
ordinary-laptop feasibility for this pilot only.
