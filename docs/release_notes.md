# Initial training package

The model is taken from the archived full-model implementation with the
UniEncoder enabled, T1 affinity masking and pooled cosine consistency. Model
parameter names and computations are preserved. The historical local ablation
edit that disables the UniEncoder is not included.

Packaging changes:

- Explicit paired manifests replace implicit dataset-specific filename rewriting.
- Missing or malformed inputs raise errors instead of silently substituting a
  different participant. Manifest validation checks split overlap.
- Python's random generator is seeded alongside NumPy and PyTorch. DataLoader
  workers use PyTorch's worker seeding. Exact historical random sequences are
  not promised by this packaging change.
- Image logging is opt-in. Nonfinite loss stops training without deleting saved
  checkpoints. Validation honors the selected FP32 setting.
- Both training and reconstruction-validation drop incomplete batches to avoid
  the existing singleton-batch covariance calculation. This does not define a
  disease-evaluation sampling policy.
- Only `repeat_aug=1` is supported, so each T1 input remains paired with one fMRI
  input. The supplied launch script fixes this setting.
- Unused NumPy internal imports, debugger listeners, laboratory launch scripts,
  dataset lists, logs, outputs and machine-specific environment exports are
  excluded. The portable dependencies reflect the reference environment.

The preprocessing document distinguishes operations implemented in the loader
from upstream registration/denoising and the atlas resources that are not
included. No checkpoint-to-manuscript-table equivalence is asserted in this
initial training package.

## Verification

Validated on the reference Linux/PyTorch environment with generated, nonclinical
inputs: manifest checks, split-overlap rejection, loader output shapes, finite
values, ROI normalization and seed repeatability. A single-GPU, one-batch FP32
training run completed forward/backward, AdamW update, checkpoint saving and
validation. This is a software smoke test, not a model-performance experiment.
