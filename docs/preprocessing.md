# Preprocessing and input contract

MUAD takes paired structural MRI and ROI-wise resting-state fMRI from the same
participant. This package starts from preprocessed inputs; it does not download
restricted imaging data or implement the entire upstream neuroimaging pipeline.

## Before the loader

The manuscript describes registration to MNI152, T1 bias-field correction and
skull stripping, and fMRI motion correction, spatial normalization, high-pass
filtering and ICA-based denoising. Functional signals are extracted from 424 ROIs
in the study's AAL-424 parcellation. The exact atlas file and ROI ordering must be
matched; another 424-column parcellation is not interchangeable. The atlas and
site-specific preprocessing commands are not bundled in this initial package.

Prepare the following for every participant:

- A 3-D, compressed NIfTI T1 image (`.nii.gz`), in the common orientation and grid
  used by the experiment (the study reports 182 × 218 × 182 voxels at 1 mm).
  The loader uses array axis 0 as the slice axis. It does not reorient or register
  images from their affines; complete and verify these operations upstream.
- A MATLAB file (`.mat`) containing `pmTS` of shape `[time, 424]`, with fixed ROI
  order, finite values and nonconstant time series in every ROI. The historical
  recording length is 490. This training preset needs at least 300 time points.
- Disjoint healthy training and validation participant lists. Keep all visits
  from one participant in a single split. Disease labels are not training targets.

## Portable manifests

Create `train.csv` and `val.csv` with this header:

```csv
subject_id,t1_path,fmri_path
example-001,../data/example-001_T1.nii.gz,../data/example-001_fmri.mat
```

Paths resolve relative to each manifest directory; absolute paths are also
accepted. Use local pseudonyms and keep real manifests out of version control.
The files in `examples/` contain invented identifiers and no actual imaging data.
Validate before training:

```bash
python scripts/check_data.py /path/to/manifests
```

The check rejects empty manifests, missing files, duplicate identifiers or paths,
and overlap between training and validation. It cannot infer health status or
recognize two different pseudonyms for the same person; check these upstream.

## Operations performed by the loader

**T1:** z-score the entire volume (including background) using its mean and
standard deviation. Select 16 slices by linearly sampling a 64-slice window
(sampling rate 4), preserving the archived sampling procedure. During training,
apply a shared random spatial crop across slices (relative area 0.5–1.0, aspect
ratio 0.75–1.3333), resize to 224 × 224 and flip horizontally with probability
0.5. No 45-degree rotation is applied by this loader.

**fMRI:** choose a 200-time-point window, with its start sampled uniformly from
100 through `recording_length - 200`, inclusive. Z-score each ROI within that
window. The model divides each ROI into ten nonoverlapping segments of length 20.
The offset 100 is measured in time points, not seconds or a universal discard
rule. A cohort with a different TR or recording length requires a separately
specified preprocessing/evaluation protocol.

**Validation:** the archived training monitor uses random slice selection,
random short-side resizing/cropping and horizontal flipping; it does not use the
training relative-area crop. fMRI windows are also sampled randomly. It monitors
reconstruction loss, not disease AUC/AP. In this package, incomplete validation
batches are dropped to avoid the original covariance regularizer's singleton
batch case. This is not a clinical evaluation protocol.

**Test-mode loader:** T1 uses a centered slice window, resize short side to 256,
and center crop to 224, with no flip. fMRI windows remain stochastic unless the
caller controls the random seed. A complete anomaly-scoring/evaluation pipeline
is outside this initial training-focused release.
