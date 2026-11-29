# PPO training diagnostics

| Seed | Final entropy | Value loss | Policy-gradient loss | Approx KL | Clip fraction | Explained variance | Training stay fraction | Training collisions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.281 | 0.413 | -0.010 | 0.008 | 0.068 | 0.070 | 8.7% | 1382 |
| 202 | 0.317 | 0.036 | -0.013 | 0.008 | 0.061 | 0.144 | 6.9% | 1157 |
| 303 | 0.364 | 2.329 | -0.006 | 0.010 | 0.042 | 0.846 | 7.8% | 1351 |

These are actual SB3 optimizer measurements at the final update and cumulative
training action counts. They are not validation metrics or proof of policy quality.
Both branches have finite nonzero backward gradients; hooks reject nonfinite
gradients during all updates. No nonfinite reward, observation, parameter or loss
was reported. An undefined explained variance would be logged as null, never zero.
TargetKL may shorten optimization epochs; collected transitions remain unchanged.
Raw optimizer JSONL and all-slot episode JSON are retained per run.

The model uses305 flattened public features and47,878 parameters: grid128,
schedule160 (all zero in these empty static stages), tasks9 and context8. Per-key
extractors are Flatten; float32 inputs are not image-normalized into a CNN.
Actor/critic each have two64-unit tanh layers, with SB3 default orthogonal initialization.
Each initial action distribution has five finite normalized probabilities; inspection
performs backward only, without an optimizer step. Phase1's larger default input
has218,118 parameters; the architecture rule remains unchanged.

A fresh postrun inspection of the exact default configuration also confirmed
218,118 parameters, 1,635 features, four vector slots, finite actor/critic backward
gradients and zero learning timesteps. No optimizer step or checkpoint save occurred
in that inspection; see `evidence/default_model_reverification.json`.

All three seeds ran24,576 transitions, in six4096-transition learning segments,
four vector slots and512-transition PPO rollouts. Constant LR/clip avoids a hidden
annealing change between segments. Validation happens after updates. Training
terminates only at the registered cap in these runs; no numerical/resource early
stop occurred. Episode totals include every vector slot, including asynchronous ends.

Stage1 has no pickup discovery because initialization is already carrying. Delivery
success is measured directly; zero pickup-event counts are expected here. This
does not validate learning a manufacturing pickup sequence or dynamic navigation.

![Validation success](plots/success.png)
![All-slot training success](plots/training_episode_success.png)
![Optimizer diagnostics](plots/training_diagnostics.png)
