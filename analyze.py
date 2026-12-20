import numpy as np,pandas as pd
p=pd.concat([pd.read_csv(f+'.csv') for f in ['points','colour','control']])
t=pd.concat([pd.read_csv(f+'.csv') for f in ['timing','colour_time']])
def auc(s,y):
 a=s[y]; b=s[~y];return ((a[:,None]>b)+.5*(a[:,None]==b)).mean()
for c,d in p.groupby('category'):
 print(c,d.file.nunique())
 def mat(m,col):
  return d[d.method==m].pivot(index='file',columns='phase',values=col)
 y=d.groupby('file').pixels.first().to_numpy()>0
 print('defect',y.sum())
 for m in ['raw','energy','linear','area','four','all','gray','colour','c4','c16']:
  a=mat(m,'hit').to_numpy()[y];s=mat(m,'score').to_numpy()
  print(m,'hits',a[:,0].sum(),round(a.mean()*100,2),'unstable',int((np.ptp(a,axis=1)>0).sum()),'all hit',a.min(1).sum(),'auc',round(np.mean([auc(v,y) for v in s.T]),4),'ms',round(t[(t.category==c)&(t.method==m)].ms.median(),3))
 a=mat('area','hit').to_numpy()[y].mean(1);f=mat('four','hit').to_numpy()[y].mean(1);b=mat('all','hit').to_numpy()[y].mean(1)
 rng=np.random.default_rng(427)
 colour=mat('colour','hit').to_numpy()[y].mean(1)
 for label,v in zip(['four-area','all-area','all-four','colour-area','colour-gray','c4-colour','c16-colour'],[f-a,b-a,b-f,colour-a,colour-mat('gray','hit').to_numpy()[y].mean(1),mat('c4','hit').to_numpy()[y].mean(1)-colour,mat('c16','hit').to_numpy()[y].mean(1)-colour]):
  print(label,'delta pp',np.round(100*np.r_[v.mean(),np.percentile(rng.choice(v,(10000,len(v))).mean(1),[2.5,97.5])],2))
 print(d[d.defect!='good'].groupby(['defect','method']).hit.mean().unstack().round(3))
