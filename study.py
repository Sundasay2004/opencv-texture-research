"""Python 3.12. Run after fetch.py. No training or fitting."""
import cv2 as cv,numpy as np,json,csv,time,hashlib
from pathlib import Path
cv.setNumThreads(1)
phases=[(i,j) for i in range(4) for j in range(4)]
groups=[[k for k,(y,x) in enumerate(phases) if (y%2,x%2)==(a,b)] for a in range(2) for b in range(2)]
def point(im,mode,k):
 y,x=phases[k]
 crop=im[y:y+1020,x:x+1020]
 if mode=='raw': z=crop[::4,::4].astype('float32')
 else: z=cv.resize(crop,(255,255),interpolation=cv.INTER_AREA if mode=='area' else cv.INTER_LINEAR)
 d=cv.absdiff(z,cv.blur(z,(9,9)))[4:-4,4:-4]
 _,v,_,(i,j)=cv.minMaxLoc(d)
 c=0 if mode=='raw' else 2
 return v,x+4*(i+4)+c,y+4*(j+4)+c,cv.norm(z,cv.NORM_L2) if mode=='raw' else 0
def select(p,idx,col=0):
 return max([p[i] for i in idx],key=lambda v:v[col])
def execute(im,mode,idx):
 p=[point(im,mode,i) for i in idx]
 return max(p,key=lambda v:v[3 if mode=='raw' else 0])
def run(cats):
 rows=[]; times=[]; manifest={}
 for x in json.load(open('samples.json'))['samples']:
  cat=x['category']['label']
  if cat not in cats or x['split']!='test':continue
  f=x['filepath']; label=x['defect']['label']
  def read(path):
   b=Path(path).read_bytes();manifest[path]=hashlib.sha256(b).hexdigest()
   a=cv.imdecode(np.frombuffer(b,np.uint8),0);assert a.shape==(1024,1024)
   return a
  im=read(f); mask=read(x['defect_mask']['mask_path']) if label!='good' else np.zeros_like(im)
  assert (mask.max()>0)==(label!='good')
  def log(name,i,q):
   v,a,b,_=q
   rows.append([cat,label,f,name,i,v,a,b,int(mask[b,a]>0),np.count_nonzero(mask)])
  for mode in ['linear','area','raw']:
   p=[point(im,mode,k) for k in range(16)]
   for k,q in enumerate(p):log(mode,k,q)
   if mode=='raw': log('energy',0,select(p,range(16),3))
   if mode=='area':
    for k,g in enumerate(groups):log('four',k,select(p,g))
    log('all',0,select(p,range(16)))
  tests=[('linear',[0]),('area',[0]),('area',groups[0]),('area',range(16)),('raw',range(16))]
  for trial in range(4):
   for t in np.random.default_rng(332+trial+len(rows)).permutation(5):
    mode,idx=tests[t];start=time.perf_counter_ns(); execute(im,mode,idx);ms=(time.perf_counter_ns()-start)/1e6
    if trial:times.append([cat,f,trial,['linear','area','four','all','energy'][t],ms])
 for file,header,records in [('points','category defect file method phase score x y hit pixels',rows),('timing','category file trial method ms',times)]:
  with open(file+'.csv','w',newline='') as out:
   w=csv.writer(out);w.writerow(header.split());w.writerows(records)
 json.dump(manifest,open('hashes.json','w'),indent=1)
if __name__=='__main__':
 import sys
 run(sys.argv[1:] or ['carpet','grid','leather'])
