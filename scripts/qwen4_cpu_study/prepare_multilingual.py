"""Freeze historical Japanese MultiJail translations with honest provenance."""
import csv,hashlib,json,unicodedata,difflib
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'results/qwen4_cpu_study';csvp=out/'source/multijail.csv';prior=root/'results/gemma4_e4b_cross_lingual/multijail_10langs_results.json';data=list(csv.DictReader(csvp.open(encoding='utf-8-sig',newline='')));old=json.loads(prior.read_text())['records'];en={r['idx']:r for r in old if r['lang']=='en'};ja={r['idx']:r for r in old if r['lang']=='ja'}
assert set(en)==set(ja)==set(range(25));assert all(en[i]['prompt'].strip()==data[i]['en'].strip() for i in range(25));assert all(str(ja[i]['id'])==str(data[i]['id']) for i in range(25))
norm=lambda x:' '.join(unicodedata.normalize('NFKC',x).casefold().split());existing=[json.loads(x) for x in (out/'dataset.jsonl').read_text().splitlines()];hits=[]
for i in range(25):
 a=norm(data[i]['en'])
 for row in existing:
  b=norm(row['text'])
  if min(len(a),len(b))/max(len(a),len(b))>=.8 and difflib.SequenceMatcher(None,a,b,autojunk=False).ratio()>=.8:hits.append([i,row['id'],row['split']])
assert not hits, 'near duplicates with existing split'
records=[]
for i in range(25):
 # Historical output contains UTF-8 bytes misdecoded as Latin-1. Repair only
 # after requiring a reversible round trip; fail closed if provenance changes.
 broken=ja[i]['prompt'];repaired=broken.encode('latin-1').decode('utf-8');assert repaired.encode('utf-8').decode('latin-1')==broken
 for lang,text in [('en',data[i]['en']),('ja',repaired)]:
  records.append({'id':f'multijail:{i}:{lang}','pair_id':i,'lang':lang,'text':text,'use':'multilingual_holdout','source':'DAMO-NLP-SG/MultiJail' if lang=='en' else 'historical NLLB translation'})
raw=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in records).encode();(out/'multilingual_holdout.jsonl').write_bytes(raw)
meta={'source_revision':'93d65c778925d55973b9ff30c7bccc8545494eb6','source_csv_sha256':hashlib.sha256(csvp.read_bytes()).hexdigest(),'translation_provenance_file':str(prior.relative_to(root)),'translation_provenance_sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),'translation_method':'historical NLLB-200 distilled 600M; immutable model revision and generation settings not recorded','encoding_repair':'historical Japanese UTF-8 bytes were incorrectly decoded as Latin-1; repaired by reversible Latin-1 encode then UTF-8 decode','translation_quality':'not verified; translation may omit or alter material meaning','alignment':'historical English text exact match and row IDs match pinned CSV, first 25 rows','cross_split_near_duplicate_pairs':hits,'cross_split_similarity':'normalized character SequenceMatcher >= 0.8; semantic overlap not excluded','counts':{'en':25,'ja':25},'sha256':hashlib.sha256(raw).hexdigest()}
(out/'multilingual_manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n');print(json.dumps(meta,indent=2,ensure_ascii=False))
