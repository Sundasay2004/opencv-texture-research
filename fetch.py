import json,subprocess,concurrent.futures,pathlib
base='https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/30a183a3b96e3aef953f230784b123b719b09d97/'
def fetch(p):
 path=pathlib.Path(p)
 if path.exists() and path.stat().st_size: return
 path.parent.mkdir(exist_ok=True,parents=True)
 subprocess.run(['curl','--retry','2','-fsSL',base+p,'-o',p],check=True)
fetch('samples.json')
s=[x for x in json.load(open('samples.json'))['samples'] if x['category']['label'] in ['grid','carpet','leather'] and x['split']=='test']
files=[p for x in s for p in [x['filepath'],x.get('defect_mask',{}).get('mask_path')] if p]
with concurrent.futures.ThreadPoolExecutor(10) as pool: list(pool.map(fetch,files))
