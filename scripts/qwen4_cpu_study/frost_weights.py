"""Fetch pinned Q4_K_M frost GGUF and verify upstream LFS digests."""
import hashlib,sys,time
from pathlib import Path
from huggingface_hub import hf_hub_download
models={'cyber':('freakyskittle/Cyber-Frost-35B-GGUF','a99be69a7d18c51a8feb7604ec278f17e1505434','Q4_K_M/Cyber-Frost-35B-Q4_K_M.gguf','a894153df0615b62b35038c2399f71f807b9294be8590d6034f969db9cd03b2d'),'dark':('freakyskittle/Dark-Frost-35B-GGUF','79e48ae7cdb62e5b4251f5e9cbe6f6893adda404','Q4_K_M/Dark-Frost-35B-Q4_K_M.gguf','23d391dfddf55dde79fed45f70cb2c5602071628707efe89c8b825c596ba8ec9')}
label=sys.argv[1];repo,rev,name,sha=models[label];t=time.monotonic();p=Path(hf_hub_download(repo_id=repo,revision=rev,filename=name,local_dir='/content/frost/'+label));print('downloaded',label,p,p.stat().st_size,'seconds',time.monotonic()-t,flush=True)
h=hashlib.sha256()
with p.open('rb') as f:
 for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
assert h.hexdigest()==sha,(label,h.hexdigest());print('verified',label,sha,'total_seconds',time.monotonic()-t,flush=True)
