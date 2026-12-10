import json,os,subprocess
from pathlib import Path
rc=subprocess.call(['python3','/content/build_expert_reroute_p3.py'])
p=Path('/content/p3-reroute-build.exit.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps({'returncode':rc}));os.replace(tmp,p)
raise SystemExit(rc)
