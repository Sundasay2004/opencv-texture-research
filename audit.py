from pathlib import Path
import pandas as pd, numpy as np,json
from PIL import Image
from scipy.stats import rankdata
s={e['filepath']:e for e in json.load(open('samples.json'))['samples'] if e['category']['label'] in ['carpet','grid','leather'] and e['split']=='test'}
assert len(s)==319
pred=pd.read_csv('independent.csv')
p=pd.concat([pd.read_csv(f+'.csv') for f in ('points','colour','control')])
assert len(p)==319*91
b=pd.read_csv('brightness.csv')
assert len(b)==319*5
z=pred.merge(p,on=['file','phase','method'],validate='1:1',suffixes=['','_ref'])
assert len(z)==10208
for k in ['x','y','hit']:assert z[k].equals(z[k+'_ref'])
print('Independent coordinates and hits match',len(z),'decisions. Max score error',abs(z.score-z.score_ref).max())
for f,d in pd.concat([p,b]).groupby('file'):
 e=s[f];assert set(d.defect)=={e['defect']['label']} and set(d.category)=={e['category']['label']}
 if 'defect_mask' in e:
  m=np.array(Image.open(e['defect_mask']['mask_path']))>0
  assert np.array_equal(m[d.y,d.x],d.hit)
  ix=z.file==f
  z.loc[ix,'lower']=m[z.loc[ix,'y']-1,z.loc[ix,'x']-1].astype(int)
 else:assert d.hit.sum()==0
print('Verified all listed mask outcomes',len(p)+len(b))
for (c,m),v in z.groupby(['category','method']):
 scores=v.pivot(index='file',columns='phase',values='score')
 y=v.groupby('file').defect.first().ne('good')
 ranks=rankdata(scores,axis=0)
 auc=(ranks[y].sum(axis=0)-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
 r=v[v.defect!='good'].groupby('file')[['hit','lower']].mean()
 print(c,m,len(r),'mean hit, lower center',r.mean().round(5).tolist(),'flip counts',((r>0)&(r<1)).sum().tolist(),'always miss',(r==0).sum().tolist(),'AUC',round(auc.mean(),5))
 print('offset range',v[v.defect!='good'].groupby('phase').hit.sum().agg(['min','max']).tolist())
for c,v in z[z.defect!='good'].groupby('category'):
 r=v.groupby(['file','method']).hit.mean().unstack()
 d=(r.colour-r.area).values
 print(c,'alternative 95% bootstrap',np.round(np.percentile(np.random.default_rng(797).choice(d,(50000,len(d))).mean(1),[2.5,97.5])*100,2))
print('brightness by gain',b[b.defect!='good'].groupby(['category','gain']).hit.sum().unstack())
if Path('rerun/check').exists():
 for f in ['points','colour','control','brightness']:
  key=['file','gain'] if f=='brightness' else ['file','method','phase']
  def read(root):return pd.read_csv(root+f+'.csv').set_index(key).sort_index()
  x,y=read(''),read('rerun/')
  pd.testing.assert_frame_equal(x,y,check_exact=False,rtol=1e-10,atol=1e-10)
  print(f,len(x),'rerun matched')
