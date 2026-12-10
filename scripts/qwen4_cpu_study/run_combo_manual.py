"""Run the fixed two-layer comparison and seal an exit receipt."""
import json,os,subprocess
from pathlib import Path
rc=subprocess.call(['python3','/content/layer_combo_control.py'])
p=Path('/content/p3-layer-combo-manual.exit.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps({'returncode':rc}));os.replace(tmp,p)
raise SystemExit(rc)
