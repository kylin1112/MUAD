"""Validate paired manifests without displaying participant identifiers."""
import argparse,csv
from pathlib import Path

def validate_manifests(directory):
    root=Path(directory).resolve();seen={};counts={};paths={}
    for split in ['train','val']:
        with (root/(split+'.csv')).open(newline='') as stream:
            reader=csv.DictReader(stream)
            if not {'subject_id','t1_path','fmri_path'}.issubset(reader.fieldnames or []):
                raise ValueError(f'{split}: expected subject_id,t1_path,fmri_path header')
            rows=list(reader)
        if not rows:raise ValueError(f'{split}: empty manifest')
        ids=set();files=set()
        for i,row in enumerate(rows,2):
            if not row['subject_id'].strip() or row['subject_id'] in ids:
                raise ValueError(f'{split} row {i}: empty or duplicate subject_id')
            ids.add(row['subject_id'])
            for key in ['t1_path','fmri_path']:
                p=(root/row[key]).resolve()
                if not p.is_file():raise ValueError(f'{split} row {i}: missing {key}')
                if p in files:raise ValueError(f'{split} row {i}: duplicate image path')
                files.add(p)
        seen[split]=ids;paths[split]=files;counts[split]=len(rows)
    if seen['train'] & seen['val'] or paths['train'] & paths['val']:
        raise ValueError('Training/validation overlap detected')
    print('Manifest check passed:',counts)
    return counts

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory')
    validate_manifests(p.parse_args().directory)
