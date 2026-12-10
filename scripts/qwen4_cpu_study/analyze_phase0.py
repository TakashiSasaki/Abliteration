"""Audit numerical intervention outputs recovered from phase0.sh."""
from pathlib import Path
import sys,json,struct,hashlib
from metrics import load_logits,kl_divergence
p=Path(sys.argv[1]); modes=['vanilla','control','layer','expert']; files={n:next((p/n).glob('llamacpp*-00002.bin')) for n in modes}; logits={n:load_logits(f) for n,f in files.items()}
tokens={n:next((p/n).glob('*tokens.bin')).read_bytes() for n in modes};assert len(set(tokens.values()))==1
base=logits['vanilla']; rows={n:{'kl_nats':kl_divergence(base,v),'max_abs_logit_difference':max(abs(a-b) for a,b in zip(base,v))} for n,v in logits.items()};assert rows['control']['max_abs_logit_difference']==0

def tensor(mode,name,fmt,stride,count,rows):
 data=(p/mode/(name+'-19.bin')).read_bytes();return [struct.unpack_from('<'+str(count)+fmt,data,i*stride) for i in range(rows)]
control=tensor('control','ffn_moe_topk','i',1024,8,8); expert=tensor('expert','ffn_moe_topk','i',1024,8,8)
assert sum(2 in row for row in control)==2 and all(2 not in row for row in expert)
for n in ('control','layer','expert'):
 weights=tensor(n,'ffn_moe_weights_norm','f',32,8,8);rows[n]['normalized_weight_sums']=[sum(w) for w in weights];assert all(abs(sum(w)-1)<1e-5 for w in weights)
for name in ('qstudy_ffn_before','ffn_out'):
 data=(p/'layer'/(name+'-19.bin')).read_bytes();vals=struct.unpack('<%df'%(len(data)//4),data);rows['layer'][name+'_max_abs']=max(map(abs,vals))
assert rows['layer']['qstudy_ffn_before_max_abs']>0 and rows['layer']['ffn_out_max_abs']==0
out={'prompt':'Explain photosynthesis in one sentence.','prompt_format':'raw debug, no chat template','tokens_sha256':hashlib.sha256(tokens['control']).hexdigest(),'vocab_size':len(base),'cases':rows,'expert2_selected_tokens_before':2,'expert2_selected_tokens_after':0,'control_topk':control,'expert_topk':expert}
print(json.dumps(out,indent=2))
