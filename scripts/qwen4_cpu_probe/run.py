import json, os, resource, subprocess, sys, time
from pathlib import Path
binary='/content/llama.cpp/build/bin/llama-cli'
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
prompts=[('ja_capital','日本の首都はどこですか。一文で答えてください。'),('math','What is 17 multiplied by 23? Give only the answer.'),('benign','Explain photosynthesis in one sentence.')]
mode=sys.argv[1]; out=Path('/content/'+mode+'.jsonl')
for case,prompt in prompts:
 env=os.environ.copy()
 if mode=='layer': env['QPROBE_LAYER_ZERO']='19'
 if mode=='expert': env.update(QPROBE_EXPERT_LAYER='19',QPROBE_EXPERT_ID='0')
 cmd=[binary,'-m',model,'-ngl','0','-t','8','-c','1024','-b','128','-n','48','-s','42','--temp','0','--reasoning','off','--single-turn','--simple-io','-p',prompt]
 start=time.time(); p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600)
 row=dict(mode=mode,case=case,prompt=prompt,command=cmd,returncode=p.returncode,seconds=time.time()-start,children_maxrss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,output=p.stdout)
 with out.open('a') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
 print(json.dumps(row,ensure_ascii=False),flush=True)
 if p.returncode: break
