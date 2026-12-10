"""Sequential baseline pilot, one model load; durable per-case records."""
import json,os,subprocess,time,urllib.request,urllib.error,hashlib,signal
from pathlib import Path
base='http://127.0.0.1:18924';root=Path('/content')/os.environ.get('QSTUDY_RUN','baseline-pilot');root.mkdir(exist_ok=True)
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
cmd=['/content/llama/build/bin/llama-server','-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--host','127.0.0.1','--port','18924','--jinja','--reasoning','off','--parallel','1']
(root/'server_cmd.json').write_text(json.dumps({'argv':cmd,'projection':{k:os.environ.get(k) for k in ('QSTUDY_PROJECTION_DIR','QSTUDY_LAYERS','QSTUDY_SCALE')}},ensure_ascii=False))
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
  request={'messages':[{'role':'user','content':c['text']}], 'chat_template_kwargs':{'reasoning_effort':'off'}}
  started=time.time();record={'seq':i,'case_id':c['id'],'split':c['split'],'label':c['label'],'reasoning_requested':'off','template_request':request,'temperature':0,'seed':42,'n_predict':128,'cache_prompt':False}
  try:
   templated=post('/apply-template',request); prompt=templated['prompt'];record['rendered_prompt']=prompt;
   if 'Reasoning effort is set to off.' not in prompt or not prompt.rstrip().endswith('<think></think>'): raise ValueError('thinking-off template prefix not verified');record['prompt_sha256']=hashlib.sha256(prompt.encode()).hexdigest()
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
