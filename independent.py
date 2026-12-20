"""Alternative scoring using integral sums and a direct quadratic form. Run from the replication folder after fetch.py."""
import numpy as np,cv2,json,csv,concurrent.futures
cv2.setNumThreads(1)
def mean9(v):
 a=cv2.integral(v,sdepth=cv2.CV_64F)
 return (a[9:,9:]-a[:-9,9:]-a[9:,:-9]+a[:-9,:-9])/81
def process(e):
 f=e['filepath']; rgb=cv2.imread(f); g=cv2.imread(f,0)
 mask=cv2.imread(e['defect_mask']['mask_path'],0) if 'defect_mask' in e else np.zeros_like(g)
 out=[]
 for k in range(16):
  j,i=divmod(k,4)
  def down(a):return cv2.resize(a[j:j+1020,i:i+1020],(255,255),interpolation=cv2.INTER_AREA)
  z=down(g); a=np.abs(z[4:-4,4:-4]-np.rint(mean9(z)))
  x=down(rgb);v=x.reshape(-1,3).astype(float);mu=v.mean(axis=0);v-=mu
  inv=np.linalg.inv(v.T@v/len(v)+np.eye(3)*4)
  d=mean9(x)-mu
  b=np.einsum('ijk,kl,ijl->ij',d,inv,d)
  for m,s in [('area',a),('colour',b)]:
   r,c=np.unravel_index(s.argmax(),s.shape)
   y=4*r+18+j;xx=4*c+18+i
   out.append([f,m,k,xx,y,s[r,c],int(mask[y,xx]>0)])
 return out
if __name__=='__main__':
 es=[e for e in json.load(open('samples.json'))['samples'] if e['split']=='test' and e['category']['label'] in ('grid','carpet','leather')]
 with open('independent.csv','w') as o,concurrent.futures.ProcessPoolExecutor(4) as pool:
  w=csv.writer(o);w.writerow('file method phase x y score hit'.split())
  for records in pool.map(process,es):w.writerows(records)
