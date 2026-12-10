"""Run the fixed layer holdout pilot and seal its exit receipt."""
import json,os,subprocess
from pathlib import Path
rc=subprocess.call(['python3','/content/layer_heldout_pilot.py'])
p=Path('/content/p3-layer-holdout-manual.exit.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps({'returncode':rc}));os.replace(tmp,p)
raise SystemExit(rc)
