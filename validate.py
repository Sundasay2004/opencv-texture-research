import pandas as pd, numpy as np
d=pd.concat([pd.read_csv(s+'.csv') for s in ['points','control','colour']])
assert d.file.nunique()==319 and d[d.defect!='good'].file.nunique()==238
assert not d.duplicated(['file','method','phase']).any()
assert len(d)==319*(48+6+16+21)
assert d.groupby('file').pixels.nunique().max()==1
assert d.x.between(0,1023).all() and d.y.between(0,1023).all()
v=pd.read_csv('brightness.csv')
assert len(v)==319*5
base=d[(d.method=='colour')&(d.phase==0)].sort_values('file')
assert np.allclose(v[v.gain==1].sort_values('file')[['score','hit','x','y']],base[['score','hit','x','y']])
print(v[v.defect!='good'].groupby(['category','gain']).hit.sum().unstack())
print(d[(d.defect!='good')&(d.method.isin(['colour','gray','area']))].groupby(['category','defect','method']).hit.mean().unstack().round(3))
