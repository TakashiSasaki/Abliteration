"""Run P3 multilingual pilot once the preceding held-out pilot exits cleanly."""
import json,os,subprocess,time
from pathlib import Path
parent=Path('/content/p3-expert-heldout-pilot.log.exit-15558.json');receipt=Path('/content/p3-expert-multilingual-manual.exit.json')
deadline=time.monotonic()+7200
while not parent.exists():
 if time.monotonic()>deadline:raise TimeoutError('preceding pilot receipt not found')
 time.sleep(10)
if json.loads(parent.read_text())['returncode']!=0:raise RuntimeError('preceding pilot failed')
rc=subprocess.call(['python3','/content/expert_multilingual_pilot.py'])
tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps({'returncode':rc}));os.replace(tmp,receipt)
raise SystemExit(rc)
