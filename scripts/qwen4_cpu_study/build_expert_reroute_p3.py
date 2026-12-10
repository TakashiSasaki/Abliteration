"""Add router exclusion to the P3 build and record before/after hashes."""
import hashlib,json,os,subprocess
from pathlib import Path
root=Path('/content/llama');paths={'graph':root/'src/llama-graph.cpp','library':root/'build/bin/libllama.so','debug':root/'build/bin/llama-debug'}
def hashes():return {k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
result={'before':hashes()};subprocess.run(['python3','/content/patch_expert_reroute.py',str(root)],check=True)
subprocess.run(['cmake','--build',str(root/'build'),'--target','llama-debug','-j','8'],check=True)
result['after']=hashes();p=Path('/content/p3-reroute-build-hashes.json');p.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
