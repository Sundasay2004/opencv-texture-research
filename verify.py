from pathlib import Path
import hashlib,json
h=json.load(open('hashes.json'))
assert len(h)==557
for f,digest in h.items(): assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
print('Verified',len(h),'images and masks')
