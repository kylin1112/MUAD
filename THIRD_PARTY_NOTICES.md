# Third-party notices

Model and training utilities are derived from Meta's MAE-ST implementation:
https://github.com/facebookresearch/mae_st

Retained source headers identify Meta Platforms, Inc. and affiliates. The
existing Attribution-NonCommercial 4.0 International license is provided in
`LICENSE` without modification.

`util/decoder/rand_augment.py` retains its upstream timm/Ross Wightman notice and
Apache-2.0 reference. See its source header and the retained license text in
`LICENSES/Apache-2.0.txt`. The package also depends on PyTorch,
torchvision, timm and the libraries listed in `requirements.txt`; their own
licenses apply to those dependencies.

MUAD-specific adaptations add paired structural/functional processing,
affinity-guided masking, joint encoding and cosine consistency. Release packaging
changes are described in `docs/release_notes.md`. Upstream attribution has not
been removed during removal of private paths and experimental artifacts.
