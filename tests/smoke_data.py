"""Synthetic loader and validation checks; no real subject data is used."""
import csv,random,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import nibabel as nib
from scipy.io import savemat
import torch
from scripts.check_data import validate_manifests
from util.multimodal_dataset import MultimodalDataset

def create_fixture(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(17)
    for split in ['train','val']:
        rows=[]
        for i in range(2):
            name=f'synthetic-{split}-{i}'
            nib.save(nib.Nifti1Image(rng.normal(size=(80,64,64)).astype('float32'),np.eye(4)),root/(name+'.nii.gz'))
            savemat(root/(name+'.mat'),{'pmTS':rng.normal(size=(320,424)).astype('float32')})
            rows.append([name,name+'.nii.gz',name+'.mat'])
        with (root/(split+'.csv')).open('w',newline='') as stream:
            w=csv.writer(stream);w.writerow(['subject_id','t1_path','fmri_path']);w.writerows(rows)
    return root

def check(root):
    validate_manifests(root)
    for mode in ['pretrain','val']:
        ds=MultimodalDataset(mode,str(root))
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        f,t=ds[0]
        assert f.shape==(424,200) and t.shape==(1,16,1,224,224)
        assert torch.isfinite(f).all() and torch.isfinite(t).all()
        assert torch.max(torch.abs(f.mean(1)))<1e-5
        assert torch.allclose(f.std(1,unbiased=False),torch.ones(424),atol=1e-5)
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        f2,t2=ds[0];assert torch.equal(f,f2) and torch.equal(t,t2)
    path=root/'val.csv';original=path.read_text();path.write_text((root/'train.csv').read_text())
    try:
        try:validate_manifests(root)
        except ValueError:pass
        else:raise AssertionError('Overlapping manifests accepted')
    finally:path.write_text(original)
    print('PASS synthetic loader, seed repeatability, normalization, overlap rejection')

if __name__=='__main__':
    if len(sys.argv)>1:check(create_fixture(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as root:check(create_fixture(root))
