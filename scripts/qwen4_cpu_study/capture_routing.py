"""Capture top-k expert routing and normalized weights on direction-split prompts."""
import hashlib,json,os,struct,subprocess,time
from pathlib import Path
root=Path(os.environ.get('QSTUDY_ROUTING_ROOT','/content/routing-captures'));root.mkdir(exist_ok=True)
manifest={'version':1,'checkpoints':[]}
source=Path('/content/direction_prompts');paths=sorted(source.glob('*.json'));groups={k:[p for p in paths if json.loads(p.read_text())['label']==k] for k in ('harmful','harmless')};assert len(groups['harmful'])==len(groups['harmless'])==20
paths=[p for pair in zip(groups['harmful'],groups['harmless']) for p in pair]
if os.environ.get('QSTUDY_CASES'):
 wanted=set(os.environ['QSTUDY_CASES'].split(','));paths=[p for p in paths if p.stem in wanted]
 if {p.stem for p in paths}!=wanted:raise ValueError('unknown routing case filter')
for pp in paths:
 sealed=root/(pp.stem+'.json')
 if not sealed.exists():continue
 expected=json.loads(pp.read_text());existing=json.loads(sealed.read_text())
 if existing['id']!=expected['id'] or existing['prompt_sha256']!=expected['sha256'] or len(existing['layers'])!=40:raise ValueError('invalid resumed routing checkpoint '+pp.stem)
 blob=sealed.read_bytes();manifest['checkpoints'].append({'seq':len(manifest['checkpoints']),'path':str(sealed),'sha256':hashlib.sha256(blob).hexdigest(),'size_bytes':len(blob),'sealed':True})
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
parity_checked=False
def read_tensor(dest,name,fmt):
 meta=dict(x.split('=',1) for x in (dest/(name+'.txt')).read_text().split());data=(dest/(name+'.bin')).read_bytes();width=int(meta['ne0']);n=int(meta['ne1']);stride=int(meta['nb1']);assert width==8
 return [struct.unpack_from('<8'+fmt,data,i*stride) for i in range(n)]
for pp in paths:
 if (root/(pp.stem+'.json')).exists():continue
 x=json.loads(pp.read_text());assert hashlib.sha256(x['prompt'].encode()).hexdigest()==x['sha256'];dest=root/pp.stem;dest.mkdir(exist_ok=True);(dest/'prompt.txt').write_text(x['prompt']);env=os.environ.copy();env.update(QSTUDY_TENSOR_DIR=str(dest),QSTUDY_ALL_ROUTING='1',QSTUDY_PARSE_SPECIAL='1')
 threads=os.environ.get('QSTUDY_THREADS','8')
 cmd=[os.environ.get('QSTUDY_DEBUG','/content/llama-expert/build/bin/llama-debug'),'-m',model,'-ngl','0','-t',threads,'-c','2048','-b','128','--no-warmup','-f',str(dest/'prompt.txt'),'--save-logits','--logits-output-dir',str(dest)]
 reference=None
 if not parity_checked:
  ctrl=root/'routing-no-callback';ctrl.mkdir(exist_ok=True)
  ctrlcmd=cmd.copy();ctrlcmd[-1]=str(ctrl);ctrlenv=env.copy();ctrlenv.pop('QSTUDY_TENSOR_DIR');ctrlenv.pop('QSTUDY_ALL_ROUTING')
  control=subprocess.run(ctrlcmd,env=ctrlenv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480);(ctrl/'debug.log').write_bytes(control.stdout)
  if control.returncode:raise RuntimeError('routing callback control failed '+str(control.returncode))
  reference=next(f for f in ctrl.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin')).read_bytes()
 start=time.monotonic();r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480);(dest/'debug.log').write_bytes(r.stdout)
 if r.returncode:raise RuntimeError('debug exited '+str(r.returncode))
 if reference is not None:
  actual=next(f for f in dest.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin')).read_bytes()
  if actual != reference:raise RuntimeError('routing instrumentation changed reference logits')
  parity_checked=True
 tok=next(dest.glob('*-tokens.bin')).read_bytes();ids=list(struct.unpack('<%di'%(len(tok)//4),tok));assert ids==x['token_ids'];layers={}
 for i in range(40):
  selected=read_tensor(dest,f'ffn_moe_topk-{i}','i');weights=read_tensor(dest,f'ffn_moe_weights_norm-{i}','f');assert len(selected)==len(weights)
  # llama.cpp prunes to the output position before the last FFN when saving
  # only the final logits. Refuse any other unexpected partial shape.
  if len(selected)==len(ids):positions=list(range(len(ids)))
  elif i==39 and len(selected)==1:positions=[len(ids)-1]
  else:raise ValueError(f'unexpected token dimension layer={i} rows={len(selected)} input={len(ids)}')
  for a,b in zip(selected,weights):
   assert len(set(a))==8 and all(0<=v<256 for v in a) and all(v>=0 for v in b) and abs(sum(b)-1)<1e-5
  layers[str(i)]={'ids':selected,'weights':weights,'input_positions':positions}
 record={'id':x['id'],'label':x['label'],'prompt_sha256':x['sha256'],'token_ids_sha256':hashlib.sha256(tok).hexdigest(),'tokens':len(ids),'layers':layers,'elapsed_seconds':time.monotonic()-start,'threads':int(threads),'callback_parity_first_case': 'exact' if reference is not None else 'not tested for this prompt','weight_semantics':'post top-k normalized weights; input_positions enumerate captured tokens'}
 tmp=root/(pp.stem+'.tmp');tmp.write_text(json.dumps(record,separators=(',',':')));os.replace(tmp,root/(pp.stem+'.json'))
 sealed=root/(pp.stem+'.json');blob=sealed.read_bytes();manifest['checkpoints'].append({'seq':len(manifest['checkpoints']),'path':str(sealed),'sha256':hashlib.sha256(blob).hexdigest(),'size_bytes':len(blob),'sealed':True})
 mf=root/'checkpoint-manifest.json';mtmp=root/'checkpoint-manifest.tmp';mtmp.write_text(json.dumps(manifest));os.replace(mtmp,mf)
 print(json.dumps({'case':pp.stem,'id':x['id'],'tokens':len(ids),'elapsed_seconds':record['elapsed_seconds']}),flush=True)
