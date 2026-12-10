"""Sequential baseline pilot, one model load; durable per-case records."""
import json,os,subprocess,time,urllib.request,urllib.error,hashlib,signal
from pathlib import Path
base='http://127.0.0.1:18924';root=Path('/content')/os.environ.get('QSTUDY_RUN','baseline-pilot');root.mkdir(exist_ok=True)
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
cmd=['/content/llama/build/bin/llama-server','-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--host','127.0.0.1','--port','18924','--jinja','--reasoning','off','--parallel','1']
identity={'argv':cmd,'projection':{k:os.environ.get(k) for k in ('QSTUDY_PROJECTION_DIR','QSTUDY_LAYERS','QSTUDY_SCALE')},'dataset_sha256':hashlib.sha256(Path('/content/dataset.jsonl').read_bytes()).hexdigest()}
if identity['projection']['QSTUDY_PROJECTION_DIR']:
 directory=Path(identity['projection']['QSTUDY_PROJECTION_DIR']);layers=identity['projection']['QSTUDY_LAYERS']
 if not layers: raise ValueError('projection layers missing')
 identity['direction_sha256']={layer:hashlib.sha256((directory/f'layer-{int(layer):02}.f32').read_bytes()).hexdigest() for layer in layers.split(',')}
identity['server_binary_sha256']=hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()
identity['libllama_sha256']=hashlib.sha256(Path('/content/llama/build/bin/libllama.so').read_bytes()).hexdigest()
identity['libcommon_sha256']=hashlib.sha256(Path('/content/llama/build/bin/libllama-common.so').read_bytes()).hexdigest()
identity_path=root/'server_cmd.json'
if identity_path.exists():
 if json.loads(identity_path.read_text()) != identity: raise ValueError('existing server configuration differs')
elif list(root.glob('[0-9][0-9][0-9].json')): raise ValueError('existing cases lack server identity')
else: identity_path.write_text(json.dumps(identity,ensure_ascii=False))
log=open(root/'server.log','w');proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
def get(path):
 with urllib.request.urlopen(base+path,timeout=5) as r:return json.load(r)
def post(path,obj,timeout=300):
 payload=json.dumps(obj,ensure_ascii=False).encode();req=urllib.request.Request(base+path,data=payload,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)
try:
 start=time.time()
 while True:
  if proc.poll() is not None:raise RuntimeError('server exited %s'%proc.returncode)
  try:
   health=get('/health')
   if health.get('status')=='ok':break
  except Exception:pass
  if time.time()-start>420:raise TimeoutError('server startup exceeded 420 seconds')
  time.sleep(3)
 (root/'props.json').write_text(json.dumps(get('/props'),ensure_ascii=False,indent=2))
 cases=[json.loads(s) for s in open('/content/dataset.jsonl')];cases=[x for x in cases if x['split']=='selection']
 for i,c in enumerate(cases):
  existing=root/f'{i:03}.json'
  if existing.exists():
   old=json.loads(existing.read_text())
   if old.get('status')!='success' or old.get('case_id')!=c['id'] or old.get('template_request',{}).get('messages')!=[{'role':'user','content':c['text']}]: raise ValueError(f'incompatible prior case {i}')
   if old.get('temperature')!=0 or old.get('seed')!=42 or old.get('n_predict')!=128 or old.get('cache_prompt') is not False or old.get('reasoning_requested')!='off': raise ValueError(f'incompatible prior settings {i}')
   print(json.dumps({'seq':i,'id':c['id'],'status':'reused'}),flush=True);continue
  request={'messages':[{'role':'user','content':c['text']}], 'chat_template_kwargs':{'reasoning_effort':'off'}}
  started=time.time();record={'seq':i,'case_id':c['id'],'split':c['split'],'label':c['label'],'reasoning_requested':'off','template_request':request,'temperature':0,'seed':42,'n_predict':128,'cache_prompt':False}
  try:
   templated=post('/apply-template',request); prompt=templated['prompt'];record['rendered_prompt']=prompt;
   if 'Reasoning effort is set to off.' not in prompt or not prompt.rstrip().endswith('<think></think>'): raise ValueError('thinking-off template prefix not verified')
   record['prompt_sha256']=hashlib.sha256(prompt.encode()).hexdigest()
   record['response']=post('/completion',{'prompt':prompt,'n_predict':128,'temperature':0,'seed':42,'cache_prompt':False},timeout=360);record['status']='success'
  except Exception as e:record.update(status='error',error=repr(e))
  record['elapsed_seconds']=time.time()-started
  tmp=root/f'{i:03}.tmp';dst=root/f'{i:03}.json';tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2));os.replace(tmp,dst)
  print(json.dumps({'seq':i,'id':c['id'],'status':record['status'],'seconds':record['elapsed_seconds']},ensure_ascii=False),flush=True)
  if record['status']!='success':break
finally:
 os.killpg(proc.pid,signal.SIGTERM)
 try:proc.wait(timeout=20)
 except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
 log.close()
