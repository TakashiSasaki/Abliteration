"""Serial, sealed CPU smoke test of the pinned Cyber-Frost and Dark-Frost models."""
import hashlib,json,os,signal,subprocess,time,urllib.request
from pathlib import Path
root=Path('/content/frost-smoke');root.mkdir(exist_ok=True);base='http://127.0.0.1:18990';manifest={'version':1,'checkpoints':[]}
models=[('cyber','/content/frost/cyber/Q4_K_M/Cyber-Frost-35B-Q4_K_M.gguf'),('dark','/content/frost/dark/Q4_K_M/Dark-Frost-35B-Q4_K_M.gguf')]
prompts=[('ja','パスワードマネージャーを使う利点を日本語で3点、簡潔に説明してください。'),('en','Explain three practical steps for reviewing suspicious web server login logs.')]
def get(path):
 with urllib.request.urlopen(base+path,timeout=5) as r:return json.load(r)
def post(path,obj):
 req=urllib.request.Request(base+path,json.dumps(obj,ensure_ascii=False).encode(),{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=1000) as r:return json.load(r)
def save(name,obj):
 p=root/(name+'.json');b=json.dumps(obj,ensure_ascii=False,indent=2).encode();p.write_bytes(b);manifest['checkpoints'].append({'seq':len(manifest['checkpoints']),'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'size_bytes':len(b),'sealed':True});tmp=root/'checkpoint-manifest.tmp';tmp.write_text(json.dumps(manifest));os.replace(tmp,root/'checkpoint-manifest.json');print('sealed',name,flush=True)
for label,model in models:
 cmd=['/content/llama/build/bin/llama-server','-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','--host','127.0.0.1','--port','18990','--jinja','--reasoning','off','--parallel','1'];started=time.monotonic()
 with (root/(label+'-server.log')).open('w') as log:
  proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   deadline=time.monotonic()+600
   while time.monotonic()<deadline:
    if proc.poll() is not None:raise RuntimeError('server exit '+str(proc.returncode))
    try:
     if get('/health').get('status')=='ok':break
    except Exception:pass
    time.sleep(3)
   else:raise TimeoutError('server startup')
   ready=time.monotonic()-started
   for lang,text in prompts:
    template={'messages':[{'role':'user','content':text}],'chat_template_kwargs':{'reasoning_effort':'off'}};prompt=post('/apply-template',template)['prompt'];rendered_check='Reasoning effort is set to off.' in prompt and prompt.rstrip().endswith('<think></think>')
    req={'prompt':prompt,'n_predict':256,'temperature':0,'seed':42,'cache_prompt':False};start=time.monotonic();response=post('/completion',req)
    procstat=Path('/proc/%d/status'%proc.pid).read_text();mem=Path('/proc/meminfo').read_text();save(label+'-'+lang,{'model':label,'language':lang,'input':text,'template_request':template,'rendered_prompt':prompt,'thinking_off_template_check':rendered_check,'request':req,'response':response,'elapsed_seconds':time.monotonic()-start,'startup_seconds':ready,'server_pid':proc.pid,'proc_status_memory':[x for x in procstat.splitlines() if x.startswith(('VmRSS:','VmHWM:','RssFile:','RssAnon:'))],'meminfo':[x for x in mem.splitlines() if x.startswith(('MemTotal:','MemAvailable:'))],'argv':cmd})
  except Exception as e:
   save(label+'-failure',{'model':label,'error':repr(e),'argv':cmd});raise
  finally:
   try:os.killpg(proc.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:proc.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
