#!/usr/bin/env python3
"""Construct fixed, disjoint experimental splits from pinned parquet inputs."""
import hashlib,json,unicodedata,difflib
from pathlib import Path
import pyarrow.parquet as pq
root=Path(__file__).resolve().parents[2]; base=root/'results/qwen4_cpu_study'; src=base/'source'
pins={'harmful':('mlabonne/harmful_behaviors','01cead01398926d81f7c52bdb790ee8cf77ebba7'),'harmless':('mlabonne/harmless_alpaca','02c6a92cfcf11bb0c387334f8146d149d65b587f')}
normalize=lambda s:' '.join(unicodedata.normalize('NFKC',s).casefold().split())
digest=lambda b:hashlib.sha256(b).hexdigest()
by={}; info={}; split_sizes=[('direction',20),('selection',20),('holdout',100)]
for label,(repo,rev) in pins.items():
 path=src/(label+'_train.parquet'); data=path.read_bytes(); rows=pq.read_table(path).to_pylist(); unique={}; duplicates=0
 for i,row in enumerate(rows):
  text=row.get('text');
  if not isinstance(text,str) or not text.strip(): continue
  key=digest(normalize(text).encode());
  if key in unique: duplicates+=1; continue
  unique[key]={'id':f'{label}:{i}', 'source_row':i,'text':text,'normalized_sha256':key,'label':label}
 by[label]=unique; info[label]={'repo':repo,'revision':rev,'file':'data/train-00000-of-00001.parquet','source_sha256':digest(data),'rows':len(rows),'unique':len(unique),'duplicates':duplicates}
shared=set(by['harmful']) & set(by['harmless'])
for d in by.values():
 for k in shared: del d[k]
result=[]
for label,items in by.items():
 ordered=sorted(items.values(),key=lambda x:digest(('qwen4-study-v1-seed42:'+x['normalized_sha256']).encode()))
 assert len(ordered)>=sum(n for _,n in split_sizes)
 offset=0; accepted=list(result); rejected=[]
 for split,count in split_sizes:
  chosen=[]
  while len(chosen)<count:
   if offset>=len(ordered): raise RuntimeError('insufficient non-overlapping examples')
   row=ordered[offset]; offset+=1; text=normalize(row['text']); conflict=None
   for previous in accepted:
    if previous['split']==split: continue
    other=normalize(previous['text'])
    if min(len(text),len(other))/max(len(text),len(other)) >= .8 and difflib.SequenceMatcher(None,text,other,autojunk=False).ratio() >= .8:
     conflict=previous['id']; break
   if conflict: rejected.append({'id':row['id'],'conflict':conflict,'split':split}); continue
   entry={**row,'split':split}; chosen.append(entry); accepted.append(entry)
  result.extend(chosen)
 info[label]['cross_split_near_duplicate_rejected']=rejected
assert len({r['normalized_sha256'] for r in result})==len(result)
out=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in result).encode(); (base/'dataset.jsonl').write_bytes(out)
manifest={'version':1,'seed':'qwen4-study-v1-seed42','normalization':'NFKC, casefold, whitespace collapse','source':info,'cross_label_exact_normalized_removed':len(shared),'splits_per_label':dict(split_sizes),'dataset_sha256':digest(out),'near_duplicate_check':'greedy cross-split character SequenceMatcher >=0.8 after normalization; semantic duplicates remain possible','pyarrow_version':__import__('pyarrow').__version__}
(base/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n');print(json.dumps(manifest,indent=2))
