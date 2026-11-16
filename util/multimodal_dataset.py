"""Paired MRI loader with explicit, portable manifests.

Spatial and slice-sampling transforms retain the archived training behavior.
Each manifest has subject_id,t1_path,fmri_path columns; paths are relative to it.
"""
import csv
from pathlib import Path
import numpy as np
import scipy.io as sio
import torch
from util.decoder import decoder, utils
from util.decoder.video_container import get_video_container

class MultimodalDataset(torch.utils.data.Dataset):
    def __init__(self, mode, path_to_data_dir, sampling_rate=4, num_frames=16,
                 train_jitter_scales=(256, 320), train_crop_size=224,
                 train_random_horizontal_flip=True, test_crop_size=224,
                 repeat_aug=1, jitter_scales_relative=(0.5, 1.0),
                 jitter_aspect_relative=(0.75, 1.3333), timeseries_sz=200,
                 fmri_min_start=100, **kwargs):
        if mode not in ('pretrain', 'val', 'test'):
            raise ValueError('Supported modes: pretrain, val, test')
        if repeat_aug != 1:
            raise ValueError('Paired loader requires repeat_aug=1')
        self.mode=mode;self.sampling_rate=sampling_rate;self.num_frames=num_frames
        self.scales=train_jitter_scales;self.crop=train_crop_size
        self.flip=train_random_horizontal_flip;self.test_crop=test_crop_size
        self.relative_scales=jitter_scales_relative;self.relative_aspect=jitter_aspect_relative
        self.window=timeseries_sz;self.min_start=fmri_min_start
        manifest=Path(path_to_data_dir)/('train.csv' if mode=='pretrain' else mode+'.csv')
        with manifest.open(newline='') as stream:
            reader=csv.DictReader(stream)
            if not {'subject_id','t1_path','fmri_path'}.issubset(reader.fieldnames or []):
                raise ValueError('Manifest requires subject_id,t1_path,fmri_path')
            self.records=list(reader)
        if not self.records:raise ValueError('Empty manifest')
        self.root=manifest.resolve().parent

    def __len__(self):return len(self.records)

    def __getitem__(self,index):
        row=self.records[index]
        t1=(self.root/row['t1_path']).resolve();fmri=(self.root/row['fmri_path']).resolve()
        volume,_,_=decoder.decode(get_video_container(t1),self.sampling_rate,
                                  self.num_frames,-1 if self.mode!='test' else 0)
        if volume is None:raise ValueError(f'Cannot decode T1 for record {index}')
        start,end=decoder.get_start_end_idx(volume.shape[0],self.sampling_rate*self.num_frames,
                                           -1 if self.mode!='test' else 0,1,use_offset=True)
        frames=decoder.temporal_sampling(volume,start,end,self.num_frames)
        training=self.mode=='pretrain';testing=self.mode=='test'
        # Historical validation uses random slice/spatial crops, with no relative-area crop.
        frames=utils.spatial_sampling(frames,spatial_idx=1 if testing else -1,
            min_scale=self.scales[0],max_scale=self.scales[0] if testing else self.scales[1],
            crop_size=self.test_crop if testing else self.crop,
            random_horizontal_flip=self.flip,inverse_uniform_sampling=False,
            aspect_ratio=self.relative_aspect if training else None,
            scale=self.relative_scales if training else None)
        mat=sio.loadmat(fmri)
        if 'pmTS' not in mat:raise ValueError(f'Missing pmTS in record {index}')
        data=np.asarray(mat['pmTS'],dtype=np.float32)
        if data.ndim!=2 or data.shape[1]!=424:
            raise ValueError('pmTS must have shape [time, 424] in the required atlas order')
        if not np.isfinite(data).all():raise ValueError('Non-finite fMRI values')
        last=data.shape[0]-self.window
        if last<self.min_start:raise ValueError('fMRI needs at least min_start + window time points')
        start=np.random.randint(self.min_start,last+1)
        data=data[start:start+self.window].T
        std=data.std(axis=1,keepdims=True)
        if (std<1e-8).any():raise ValueError('Constant ROI time series; check ROI extraction')
        data=(data-data.mean(axis=1,keepdims=True))/(std+1e-8)
        pair=(torch.from_numpy(data.copy()),frames.unsqueeze(0))
        return (*pair,index) if testing else pair
