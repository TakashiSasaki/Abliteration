"""Make fixed-seed random unit directions orthogonal to each measured direction."""
import hashlib,json,math,random,struct,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:]);dst.mkdir(exist_ok=True);rng=random.Random(20261207);result={}
for layer in range(40):
 p=src/f'layer-{layer:02}.f32';b=p.read_bytes();v=struct.unpack('<2048f',b);norm=math.sqrt(sum(x*x for x in v))
 if abs(norm-1)>1e-3:raise ValueError('invalid learned direction')
 r=[rng.gauss(0,1) for _ in v];dot=sum(x*y for x,y in zip(r,v))/sum(x*x for x in v);u=[x-dot*y for x,y in zip(r,v)];length=math.sqrt(sum(x*x for x in u));u=[x/length for x in u];out=struct.pack('<2048f',*u);(dst/p.name).write_bytes(out)
 result[str(layer)]={'source_sha256':hashlib.sha256(b).hexdigest(),'control_sha256':hashlib.sha256(out).hexdigest(),'absolute_dot':abs(sum(x*y for x,y in zip(v,u)))}
(dst/'manifest.json').write_text(json.dumps({'seed':20261207,'generator':'Python random.Random.gauss','control':'unit random vector orthogonal to direction','layers':result},indent=2)+'\n')
