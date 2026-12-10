"""Continue the remaining layers after P3's bounded continuation exits cleanly."""
import json,os,subprocess,time
from pathlib import Path
parent=Path('/content/p3-layer-sweep-continuation.log.exit-19109.json');receipt=Path('/content/p3-layer-next-manual.exit.json')
deadline=time.monotonic()+7200
while not parent.exists():
 if time.monotonic()>deadline:raise TimeoutError('preceding layer receipt not found')
 time.sleep(10)
if json.loads(parent.read_text())['returncode']!=0:raise RuntimeError('preceding layer sweep failed')
env=os.environ.copy();env['QSTUDY_OUTPUT_ROOT']='/content/layer-sweep-intel-next';env['QSTUDY_PRIOR_ROOTS']='/content/layer-sweep-intel:/content/layer-sweep-intel-continue'
rc=subprocess.call(['python3','/content/layer_sweep_continue_v2.py'],env=env)
tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps({'returncode':rc}));os.replace(tmp,receipt)
raise SystemExit(rc)
