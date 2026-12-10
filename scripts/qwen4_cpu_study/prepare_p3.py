"""Prepare the pinned CPU model or source in a fresh Colab VM."""
import hashlib, os, pathlib, subprocess, sys, tarfile, urllib.request

root=pathlib.Path('/content')
if sys.argv[1]=='weights':
    from huggingface_hub import hf_hub_download
    hashes=['e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76','419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4']
    for i,sha in enumerate(hashes,1):
        name=f'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-{i:05d}-of-00002.gguf'
        p=pathlib.Path(hf_hub_download(repo_id='unsloth/Qwen4-35B-A3B-GGUF',filename=name,revision='85a51187d937d87d799be9a10fa30732ee31432c',local_dir=str(root/'qwen4')))
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        if h.hexdigest()!=sha:raise ValueError('weight digest mismatch '+name)
        print('verified',name,sha,flush=True)
elif sys.argv[1]=='source':
    rev='6606b17dd38199a6320ea788536ab14007ebe60c';archive=root/'llama-source.tar.gz'
    urllib.request.urlretrieve('https://github.com/ggml-org/llama.cpp/archive/'+rev+'.tar.gz',archive)
    with tarfile.open(archive) as t:t.extractall(root,filter='data')
    os.rename(root/('llama.cpp-'+rev),root/'llama')
    for patch in ('instrument_debug.py','patch_projection.py','patch_expert_output.py'):
        subprocess.run(['python3',str(root/patch),str(root/'llama')],check=True)
    subprocess.run(['cmake','-S',str(root/'llama'),'-B',str(root/'llama/build'),'-DCMAKE_BUILD_TYPE=Release','-DGGML_NATIVE=ON','-DLLAMA_CURL=OFF'],check=True)
    subprocess.run(['cmake','--build',str(root/'llama/build'),'--target','llama-debug','llama-server','-j','8'],check=True)
    print('source build ready',flush=True)
else:raise ValueError('expected source or weights')
