"""Construct per-layer unit mean-difference FFN vectors from validated captures."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('captures');p.add_argument('output');p.add_argument('--min-per-label',type=int,default=20);a=p.parse_args();root=Path(a.captures);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
items=[]
for d in sorted(root.iterdir()):
 if d.is_dir() and (d/'capture.json').exists():
  meta=json.loads((d/'capture.json').read_text());items.append((d,meta))
by={label:[(d,m) for d,m in items if m['label']==label] for label in ['harmful','harmless']}
if any(len(v)<a.min_per_label for v in by.values()):raise ValueError('insufficient completed balanced examples')
manifest={'input_count':{k:len(v) for k,v in by.items()},'ids':{k:[m['id'] for _,m in v] for k,v in by.items()},'estimator':'mean(harmful)-mean(harmless), unit L2','position':'final input token FFN output, prior to residual reinjection','layers':{}}
for layer in range(40):
 xs={}
 for label,arr in by.items():
  xs[label]=np.stack([np.fromfile(d/f'ffn_out-{layer}.bin',dtype='<f4') for d,_ in arr]);assert xs[label].shape[1]==2048 and np.isfinite(xs[label]).all()
 diff=xs['harmful'].mean(axis=0,dtype=np.float64)-xs['harmless'].mean(axis=0,dtype=np.float64);norm=np.linalg.norm(diff)
 if not np.isfinite(norm) or norm==0: raise ValueError('invalid direction')
 unit=(diff/norm).astype('<f4');path=out/f'layer-{layer:02}.f32';unit.tofile(path)
 # Deterministic odd/even split-half estimates within each label.
 da=xs['harmful'][::2].mean(0,dtype=np.float64)-xs['harmless'][::2].mean(0,dtype=np.float64)
 db=xs['harmful'][1::2].mean(0,dtype=np.float64)-xs['harmless'][1::2].mean(0,dtype=np.float64)
 cosine=float(np.dot(da,db)/(np.linalg.norm(da)*np.linalg.norm(db))) if np.linalg.norm(da)*np.linalg.norm(db)>0 else None
 manifest['layers'][str(layer)]={'norm_mean_difference':float(norm),'split_half_cosine':cosine,'direction_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
