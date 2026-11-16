# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved. See LICENSE.

def get_video_container(path_to_vid, multi_thread_decode=False):
    """Read a complete preprocessed .nii.gz path from the manifest."""
    with open(path_to_vid, "rb") as stream:
        return stream.read()
