# Historical PPO runtime (informational, not Phase 1 requirements)

Checkpoint metadata records Windows 11, Python 3.13.13, Stable-Baselines3 2.8.0,
Torch 2.12.0+cpu, NumPy 2.4.4, Gymnasium 1.2.3 and Cloudpickle 3.1.2.
The original declared requirements instead pinned the older Python 3.10-compatible
package stack. The pinned-stack load failure (`numpy._core.numeric`) was reproduced.

The matching preinstalled Python 3.13 runtime was used for the historical audit's
read-only inference diagnostics. No installation or historical model retraining is
part of rehabilitation. The checkpoint remains labeled an unsuccessful historical
controller, with incompatible observation v1. Do not patch deserialization to run
it against observation v2. Use the manifest and original audit for provenance.
