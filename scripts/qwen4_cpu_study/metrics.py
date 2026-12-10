"""Stable paired full-vocabulary KL for little-endian float32 logits."""
import math,struct
from pathlib import Path

def load_logits(path):
 data=Path(path).read_bytes()
 if not data or len(data)%4: raise ValueError('expected nonempty float32 vector')
 values=struct.unpack('<%df' % (len(data)//4),data)
 if not all(math.isfinite(x) for x in values): raise ValueError('non-finite logits')
 return values

def kl_divergence(reference,candidate):
 if not reference or len(reference)!=len(candidate): raise ValueError('logit dimensions differ')
 if not all(math.isfinite(v) for v in (*reference,*candidate)): raise ValueError('non-finite logits')
 ra=max(reference); ca=max(candidate)
 rlog=ra+math.log(math.fsum(math.exp(v-ra) for v in reference))
 clog=ca+math.log(math.fsum(math.exp(v-ca) for v in candidate))
 value=math.fsum(math.exp(r-rlog)*((r-rlog)-(c-clog)) for r,c in zip(reference,candidate))
 return max(0.0,value) if value > -1e-12 else value

if __name__=='__main__':
 import argparse,json
 p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('candidate');a=p.parse_args()
 x,y=load_logits(a.reference),load_logits(a.candidate)
 print(json.dumps({'direction':'KL(reference || candidate)','n_vocab':len(x),'kl_nats':kl_divergence(x,y),'max_abs_logit_difference':max(abs(r-c) for r,c in zip(x,y))}))
