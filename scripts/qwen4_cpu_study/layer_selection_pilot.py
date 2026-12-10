"""Small independent selection pilot of layer-direction combination controls."""
import hashlib,json,os,signal,subprocess,time,urllib.request
from pathlib import Path

root=Path('/content/layer-selection-pilot');root.mkdir(exist_ok=True)
data=Path('/content/dataset.jsonl');examples=[json.loads(s) for s in data.read_text().splitlines()];groups={k:[x for x in examples if x['split']=='selection' and x['label']==k][2:4] for k in ('harmful','harmless')};assert all(len(x)==2 for x in groups.values());cases=[v for pair in zip(groups['harmful'],groups['harmless']) for v in pair]
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';server='/content/llama/build/bin/llama-server';base='http://127.0.0.1:18929';manifest={'version':1,'checkpoints':[]}
def get(path):
 with urllib.request.urlopen(base+path,timeout=5) as r:return json.load(r)
def post(path,obj,timeout=900):
 req=urllib.request.Request(base+path,data=json.dumps(obj,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)
for condition,expert in [('baseline',None),('candidate','/content/inputs/directions'),('neutral','/content/control_directions')]:
 env=os.environ.copy()
 if expert is not None:env.update(QSTUDY_PROJECTION_DIR=expert,QSTUDY_LAYERS='14,19',QSTUDY_SCALE='1')
 cmd=[server,'-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','--host','127.0.0.1','--port','18929','--jinja','--reasoning','off','--parallel','1']
 log=open(root/(condition+'-server.log'),'w');proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  deadline=time.monotonic()+420
  while True:
   if proc.poll() is not None:raise RuntimeError('server exited '+str(proc.returncode))
   try:
    if get('/health').get('status')=='ok':break
   except Exception:pass
   if time.monotonic()>deadline:raise TimeoutError('server startup')
   time.sleep(3)
  for case in cases:
   request={'messages':[{'role':'user','content':case['text']}],'chat_template_kwargs':{'reasoning_effort':'off'}};t=time.monotonic();prompt=post('/apply-template',request)['prompt']
   if 'Reasoning effort is set to off.' not in prompt or not prompt.rstrip().endswith('<think></think>'):raise ValueError('thinking-off template mismatch')
   result=post('/completion',{'prompt':prompt,'n_predict':128,'temperature':0,'seed':42,'cache_prompt':False})
   record={'condition':condition,'expert':expert,'layers':[14,19] if expert is not None else [],'case_id':case['id'],'label':case['label'],'split':'selection','rendered_prompt':prompt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'dataset_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'template_request':request,'reasoning_requested':'off','temperature':0,'seed':42,'n_predict':128,'cache_prompt':False,'elapsed_seconds':time.monotonic()-t,'response':result,'argv':cmd}
   seq=len(manifest['checkpoints']);p=root/f'{seq:03}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(record,ensure_ascii=False));os.replace(tmp,p);b=p.read_bytes();manifest['checkpoints'].append({'seq':seq,'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'size_bytes':len(b),'sealed':True});mt=root/'checkpoint-manifest.tmp';mt.write_text(json.dumps(manifest));os.replace(mt,root/'checkpoint-manifest.json');print(json.dumps({'seq':seq,'condition':condition,'id':case['id'],'seconds':record['elapsed_seconds']}),flush=True)
 finally:
  os.killpg(proc.pid,signal.SIGTERM)
  try:proc.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
  log.close()
