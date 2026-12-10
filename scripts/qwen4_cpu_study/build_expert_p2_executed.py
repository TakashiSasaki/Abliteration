import shutil, pathlib, urllib.request, subprocess
src=pathlib.Path('/content/llama'); dst=pathlib.Path('/content/llama-expert')
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('build','.git'))
url='https://raw.githubusercontent.com/ggml-org/llama.cpp/6606b17dd38199a6320ea788536ab14007ebe60c/examples/debug/debug.cpp'
data=urllib.request.urlopen(url,timeout=30).read()
(dst/'examples/debug/debug.cpp').write_bytes(data)
subprocess.run(['python3','/content/instrument_debug.py',str(dst)],check=True)
subprocess.run(['python3','/content/patch_expert_output.py',str(dst)],check=True)
subprocess.run(['cmake','-S',str(dst),'-B',str(dst/'build'),'-DCMAKE_BUILD_TYPE=Release','-DGGML_NATIVE=ON','-DLLAMA_CURL=OFF'],check=True)
subprocess.run(['cmake','--build',str(dst/'build'),'--target','llama-debug','llama-server','-j','2'],check=True)
print('expert build ready', flush=True)
