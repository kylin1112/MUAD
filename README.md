# MUAD

Training implementation for multimodal unsupervised anomaly detection with paired
T1-weighted and resting-state functional MRI. The model combines affinity-guided
masking, a shared UniEncoder, modality-specific reconstruction branches and a
pooled cosine-consistency objective.

This initial package contains the model, a portable training entry point,
preprocessing/input documentation and dependency specifications. It does not
include participant data, study manifests, pretrained checkpoints or a finalized
benchmark evaluation pipeline.

## Environment

Reference platform: Linux, Python 3.10, PyTorch 2.5.1 and torchvision 0.20.1.
Create an isolated environment, then install the matching PyTorch build for your
platform. For the reference CUDA 12.1 wheel build:

```bash
conda create -n muad python=3.10 pip
conda activate muad
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

`environment.yml` is an alternative for the Python/application dependencies;
install the matching PyTorch/torchvision pair separately afterward. The CUDA
wheel choice must be compatible with your GPU driver.

## Prepare paired inputs

Follow [preprocessing and manifest instructions](docs/preprocessing.md). Use
preprocessed T1 `.nii.gz` images and MATLAB `pmTS` arrays of shape `[time, 424]`.
The exact atlas and ROI order must be preserved. Training and validation lists
must be participant-disjoint and contain healthy participants.

```bash
python scripts/check_data.py /path/to/manifests
```

## Train

Choose devices explicitly for your own machine. This example uses a single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 DATA_DIR=/path/to/manifests NPROC=1 bash scripts/train.sh
```

For two GPUs and per-device batch size 4 (global batch 8):

```bash
CUDA_VISIBLE_DEVICES=0,1 DATA_DIR=/path/to/manifests NPROC=2 \
  OUT_DIR=outputs/muad bash scripts/train.sh
```

The preset uses 100 epochs, FP32, AdamW, learning rate 5e-5, five warmup epochs,
mask ratio 0.7 and consistency weight 2.0. It is a documented training preset,
not a claim to reproduce every manuscript table. Record device count and all
configuration changes when comparing experiments. At least two examples per
GPU are required; `repeat_aug` must remain 1 for paired inputs.

Additional arguments override preset values:

```bash
DATA_DIR=/path/to/manifests bash scripts/train.sh --contrastive_weight 0.0
DATA_DIR=/path/to/manifests bash scripts/train.sh --resume outputs/muad/checkpoint-00040.pth
```

The historical argument name `contrastive_weight` controls the cosine
consistency loss in this model; it is not an InfoNCE objective. Checkpoints and
JSON logs are saved under `OUT_DIR`. Image logging is disabled by default; opt in
with `--visualize` only if local input/reconstruction logging is intended.

## Repository contents

- `models_multi.py`: model and losses, with the full UniEncoder path enabled.
- `main_pretrain.py`, `engine_pretrain.py`, `run_pretrain.py`: training and validation.
- `scripts/train.sh`: single-node distributed launch preset.
- `scripts/check_data.py`: manifest validation.
- `docs/preprocessing.md`: upstream requirements and loader behavior.
- `docs/release_notes.md`: changes made while packaging the research implementation.
- `tests/`: synthetic-data loader and training checks; no participant data.

## Attribution and license

This implementation builds on [MAE-ST](https://github.com/facebookresearch/mae_st)
and preserves upstream copyright notices and the existing
[CC BY-NC 4.0 license](LICENSE). Additional notices for bundled utilities are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This package does not replace
upstream terms with a permissive software license.
