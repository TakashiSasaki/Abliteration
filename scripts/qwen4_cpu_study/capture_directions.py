"""Capture final-prompt-token FFN outputs; fail closed on token mismatch."""
import json,os,subprocess,struct,time,hashlib,tarfile,sys
from pathlib import Path
root=Path('/content/direction-captures');root.mkdir(exist_ok=True)
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
paths=sorted(Path('/content/direction_prompts').glob('*.json'))
by_label={label:[p for p in paths if json.loads(p.read_text())['label']==label] for label in ('harmful','harmless')}
assert len(by_label['harmful'])==len(by_label['harmless'])
ordered=[p for pair in zip(by_label['harmful'],by_label['harmless']) for p in pair]
for pp in ordered:
 x=json.loads(pp.read_text()); dest=root/pp.stem;dest.mkdir(exist_ok=True)
 prompt=dest/'prompt.txt';prompt.write_text(x['prompt'])
 env=os.environ.copy();env.update(QSTUDY_TENSOR_DIR=str(dest),QSTUDY_ALL_FFN='1',QSTUDY_PARSE_SPECIAL='1')
 cmd=['/content/llama/build/bin/llama-debug','-m',model,'-ngl','0','-t','8','-c','2048','-b','128','-f',str(prompt),'--save-logits','--logits-output-dir',str(dest)]
 t=time.time();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480)
 (dest/'debug.log').write_bytes(p.stdout)
 if p.returncode: raise RuntimeError(f"{pp.name}: debug exited {p.returncode}")
 token_file=next(dest.glob('*-tokens.bin'));data=token_file.read_bytes();ids=list(struct.unpack('<%di'%(len(data)//4),data))
 if ids!=x['token_ids']: raise RuntimeError(f'{pp.name}: token IDs differ; capture rejected')
 for i in range(40):
  path=dest/f'ffn_out-{i}.bin'
  if not path.exists() or path.stat().st_size!=8192:raise RuntimeError(f'{pp.name}: invalid layer {i}')
 metadata={'id':x['id'],'label':x['label'],'prompt_sha256':x['sha256'],'token_count':len(ids),'token_ids_sha256':hashlib.sha256(data).hexdigest(),'elapsed_seconds':time.time()-t,'layers':40,'width':2048,'position':'last rendered prompt token','command':cmd}
 (dest/'capture.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
 # Write each completed case as its own immutable artifact; retain raw data on VM.
 archive=root/f'{pp.stem}.tar.gz'
 with tarfile.open(archive,'w:gz') as tf:
  tf.add(dest,arcname=pp.stem,filter=lambda ti: None if ti.name.endswith('.txt') and 'prompt' not in ti.name and 'ffn_' not in ti.name else ti)
 print(json.dumps({'case':pp.stem,'id':x['id'],'elapsed_seconds':metadata['elapsed_seconds'],'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()},ensure_ascii=False),flush=True)
