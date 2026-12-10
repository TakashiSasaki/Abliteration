"""Verify callback-only logits for each prompt in the expert comparison."""
import hashlib,json,os,subprocess,time
from pathlib import Path
root=Path('/content/expert-callback-parity');root.mkdir(exist_ok=True)
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';debug='/content/llama/build/bin/llama-debug'
rows=[]
for case in ('000','001','020','021'):
 d=root/case;d.mkdir();env=os.environ.copy();env.update(QSTUDY_TENSOR_DIR=str(d),QSTUDY_PARSE_SPECIAL='1')
 cmd=[debug,'-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','-f','/content/inputs/'+case+'.txt','--save-logits','--logits-output-dir',str(d)]
 t=time.monotonic();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480);(d/'debug.log').write_bytes(p.stdout)
 if p.returncode:raise RuntimeError('debug failure '+str(p.returncode))
 def files(path):return next(f for f in path.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin')),next(path.glob('*-tokens.bin'))
 a,at=files(Path('/content/layer-sweep-intel/reference')/case);b,bt=files(d);assert at.read_bytes()==bt.read_bytes()
 exact=a.read_bytes()==b.read_bytes();rows.append({'case':case,'exact':exact,'reference_sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'callback_sha256':hashlib.sha256(b.read_bytes()).hexdigest(),'elapsed_seconds':time.monotonic()-t});print(json.dumps(rows[-1]),flush=True)
 if not exact:raise RuntimeError('callback parity mismatch '+case)
(root/'result.json').write_text(json.dumps(rows,indent=2))
