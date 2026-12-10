"""Audit expert masking on one fixed rendered prompt; retain all numeric evidence."""
import hashlib, json, os, struct, subprocess, time
from pathlib import Path
from metrics import load_logits, kl_divergence

root=Path('/content/expert-output-control');root.mkdir(exist_ok=True)
prompt=Path('/content/inputs/000.txt')
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
debug='/content/llama-expert/build/bin/llama-debug'

def tensor(dest,name,fmt,masked=False):
    name+='-19';meta=dict(x.split('=',1) for x in (dest/(name+'.txt')).read_text().split())
    data=(dest/(name+'.bin')).read_bytes()
    if masked:
        assert int(meta['ne0'])==1 and int(meta['ne1'])==8
        count=int(meta['ne2']);stride=int(meta['nb2'])
    else:
        assert int(meta['ne0'])==8
        count=int(meta['ne1']);stride=int(meta['nb1'])
    return [struct.unpack_from('<8'+fmt,data,i*stride) for i in range(count)]

def run(mode,expert=None):
    d=root/mode;d.mkdir()
    env=os.environ.copy();env.update(QSTUDY_TENSOR_DIR=str(d),QSTUDY_PARSE_SPECIAL='1')
    if expert is not None:env.update(QSTUDY_EXPERT_ZERO_LAYER='19',QSTUDY_EXPERT_ZERO_ID=str(expert))
    cmd=[debug,'-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','-f',str(prompt),'--save-logits','--logits-output-dir',str(d)]
    t=time.monotonic();r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480);(d/'debug.log').write_bytes(r.stdout)
    if r.returncode:raise RuntimeError(mode+' exited '+str(r.returncode))
    tok=next(d.glob('*-tokens.bin')).read_bytes();logit=next(f for f in d.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin'))
    return {'tokens':tok,'logits':load_logits(logit),'ids':tensor(d,'ffn_moe_topk','i'),'weights':tensor(d,'ffn_moe_weights_norm','f'),'masked':tensor(d,'qstudy_expert_masked_weights','f',True) if expert is not None else None,'seconds':time.monotonic()-t}

base=run('baseline');chosen=base['ids'][-1][0];used={i for row in base['ids'] for i in row};inactive=next(i for i in range(256) if i not in used)
active=run('active',chosen);neutral=run('inactive',inactive)
for x in (active,neutral):
    assert x['tokens']==base['tokens'] and x['ids']==base['ids']
    assert x['weights']==base['weights']
for mode,x,e in [('active',active,chosen),('inactive',neutral,inactive)]:
    for ids,original,masked in zip(base['ids'],base['weights'],x['masked']):
        for expert,w,m in zip(ids,original,masked):
            assert abs(m-(0.0 if expert==e else w)) < 1e-7
assert base['logits']==neutral['logits'], 'inactive expert control altered logits'
result={'prompt_sha256':hashlib.sha256(prompt.read_bytes()).hexdigest(),'layer':19,'active_expert':chosen,'inactive_expert':inactive,'selected_tokens':sum(chosen in row for row in base['ids']),'token_ids_sha256':hashlib.sha256(base['tokens']).hexdigest(),'baseline_vs_inactive_logits_exact':True,'active_kl_nats':kl_divergence(base['logits'],active['logits']),'active_max_abs_logit_difference':max(abs(a-b) for a,b in zip(base['logits'],active['logits'])),'seconds':{k:v['seconds'] for k,v in [('baseline',base),('active',active),('inactive',neutral)]},'note':'Output masking preserves top-k and does not renormalize; one selection prompt only.'}
(root/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
