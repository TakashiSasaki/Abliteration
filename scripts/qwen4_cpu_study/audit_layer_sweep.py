"""Independently verify sealed layer sweep logits and recompute paired KL."""
import argparse
import hashlib
import json
import math
import struct
import tarfile
from pathlib import Path

def read(t, name):
    f = t.extractfile(name)
    if f is None:
        raise ValueError(f'missing {name}')
    return f.read()

def floats(data):
    if not data or len(data) % 4:
        raise ValueError('invalid float32 logits')
    v = struct.unpack('<%df' % (len(data)//4), data)
    if not all(map(math.isfinite, v)):
        raise ValueError('non-finite logits')
    return v

def token_name(logit_path):
    return logit_path[:-4] + '-tokens.bin'

def tokens(data):
    if len(data)%4:
        raise ValueError('invalid token IDs')
    return list(struct.unpack('<%di' % (len(data)//4),data))

def kl(p, q):
    if len(p) != len(q):
        raise ValueError('vocabulary differs')
    pm, qm = max(p), max(q)
    ps = math.fsum(math.exp(x-pm) for x in p)
    qs = math.fsum(math.exp(x-qm) for x in q)
    log_ratio_constant = qm - pm + math.log(qs/ps)
    return math.fsum(math.exp(x-pm)/ps * (x-y+log_ratio_constant) for x,y in zip(p,q))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory', type=Path)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--planned-layers', type=int, default=40)
    a = ap.parse_args()
    manifest = json.loads(a.manifest.read_text())
    expected = {x['seq']:x for x in manifest['checkpoints']}
    archive = a.directory/'segment-000.tar.gz'
    def verify(path, seq):
        b = path.read_bytes()
        entry = expected[seq]
        if len(b) != entry['size_bytes'] or hashlib.sha256(b).hexdigest() != entry['sha256']:
            raise ValueError(f'checkpoint {seq} hash/size mismatch')
    verify(archive, 0)
    with tarfile.open(archive) as t:
        base = json.loads(read(t, 'baseline.json'))
        reference = {}
        for case, item in base['reference'].items():
            b = read(t,item['path'])
            if hashlib.sha256(b).hexdigest() != item['logits_sha256']:
                raise ValueError(f'reference digest mismatch {case}')
            if tokens(read(t,token_name(item['path']))) != base['tokens'][case]:
                raise ValueError(f'reference token mismatch {case}')
            z = read(t,base['zero'][case]['path'])
            if b != z:
                raise ValueError(f'zero control mismatch {case}')
            reference[case] = floats(b)
    results=[]
    for seq in sorted(expected):
        if seq == 0:
            continue
        path=a.directory/f'segment-{seq:03}.tar.gz'
        if not path.exists():
            continue
        verify(path,seq)
        with tarfile.open(path) as t:
            names=[m.name for m in t.getmembers() if m.name.endswith('/results.json')]
            if len(names)!=1:
                raise ValueError(f'unexpected result files: {names}')
            rows=json.loads(read(t,names[0]))
            if {x['case'] for x in rows} != set(reference):
                raise ValueError(f'incomplete cases: {seq}')
            for row in rows:
                b=read(t,row['path'])
                if hashlib.sha256(b).hexdigest()!=row['logits_sha256']:
                    raise ValueError(f'logits digest mismatch: {seq}')
                if tokens(read(t,token_name(row['path']))) != base['tokens'][row['case']]:
                    raise ValueError(f'token mismatch: {seq} {row["case"]}')
                value=kl(reference[row['case']],floats(b))
                if abs(value-row['kl_nats']) > 1e-10:
                    raise ValueError(f'KL mismatch: {seq} {row["case"]} {value}')
                results.append({'seq':seq,'layer':row['layer'],'case':row['case'],'kl_nats':value})
    missing=[seq for seq in sorted(expected) if not (a.directory/f'segment-{seq:03}.tar.gz').exists()]
    a.output.write_text(json.dumps({'checked':results,'missing_segments':missing,'planned_layers':a.planned_layers,'direction':'KL(reference || intervention), nats','warning':'Four selection cases only; KL is not refusal or utility.'},indent=2)+'\n')
    print(json.dumps({'checked_layers':len(results)//len(reference),'missing_segments':missing}))

if __name__ == '__main__':
    main()
