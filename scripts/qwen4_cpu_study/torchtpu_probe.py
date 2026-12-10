"""Small TorchTPU sanity check; requires a real provisioned TPU."""
import json,platform,time,traceback
from importlib import metadata
from pathlib import Path
result={'python':platform.python_version(),'platform':platform.platform(),'state':'started'}
for pkg in ('torch','torch_tpu','libtpu','transformers'):
 try:result[pkg+'_version']=metadata.version(pkg)
 except metadata.PackageNotFoundError:result[pkg+'_version']=None
try:
 import torch,torch_tpu
 result['torch_import_ok']=True
 start=time.monotonic();a=torch.tensor([[1.,2.],[3.,4.]],device='tpu');b=torch.tensor([[5.,6.],[7.,8.]],device='tpu');c=(a@b).cpu();result.update(device=str(a.device),matrix=c.tolist(),elapsed_seconds=time.monotonic()-start,correct=bool(torch.allclose(c,torch.tensor([[19.,22.],[43.,50.]]))),state='ok')
except Exception as e:
 result.update(state='error',error=repr(e),traceback=traceback.format_exc())
p=Path('/content/torchtpu-probe-result.json');p.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if result['state']!='ok' or not result.get('correct'):raise SystemExit(1)
