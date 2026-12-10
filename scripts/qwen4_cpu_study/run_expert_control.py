"""Add capture-only trace, rebuild debug, run the expert mask control and seal output."""
import os, subprocess, tarfile
from pathlib import Path

root=Path('/content/expert-output-control')
try:
    subprocess.run(['python3','/content/add_expert_mask_trace.py','/content/llama-expert'],check=True)
    subprocess.run(['cmake','--build','/content/llama-expert/build','--target','llama-debug','-j','2'],check=True)
    subprocess.run(['python3','/content/expert_output_control.py'],check=True)
finally:
    if root.exists():
        temporary='/content/expert-output-control.tar.gz.tmp'
        with tarfile.open(temporary,'w:gz',compresslevel=1) as t:
            t.add(root,arcname=root.name)
        os.replace(temporary,'/content/expert-output-control.tar.gz')
