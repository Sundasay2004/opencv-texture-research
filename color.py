from study import *
def color(im,k):
 y,x=phases[k]
 z=cv.resize(im[y:y+1020,x:x+1020],(255,255),interpolation=cv.INTER_AREA).astype('float32')
 m,c=cv.calcCovarMatrix(z.reshape(-1,3),None,cv.COVAR_NORMAL|cv.COVAR_ROWS|cv.COVAR_SCALE)
 # Regularize in input intensity units. Whiten a local patch mean with the global covariance.
 W=np.linalg.inv(np.linalg.cholesky(m+4*np.eye(3)))
 h=cv.blur(z,(9,9))[4:-4,4:-4]
 a,b,d=cv.split(cv.transform(h,np.column_stack([W,-W@c.T]).astype('float32')))
 _,v,_,(i,j)=cv.minMaxLoc(a*a+b*b+d*d)
 return v,x+4*(i+4)+2,y+4*(j+4)+2
def run_color(cats):
 rows=[];times=[]
 for x in json.load(open('samples.json'))['samples']:
  cat=x['category']['label']
  if cat not in cats or x['split']!='test':continue
  f=x['filepath'];label=x['defect']['label'];im=cv.imread(f)
  mask=cv.imread(x['defect_mask']['mask_path'],0) if label!='good' else np.zeros(im.shape[:2],np.uint8)
  assert im.shape==(1024,1024,3) and mask.shape==im.shape[:2]
  p=[color(im,i) for i in range(16)]
  def log(name,i,q):
   v,a,b=q
   rows.append([cat,label,f,name,i,v,a,b,int(mask[b,a]>0),np.count_nonzero(mask)])
  for k,q in enumerate(p):log('colour',k,q)
  for k,g in enumerate(groups):log('c4',k,select(p,g))
  log('c16',0,select(p,range(16)))
  for trial in range(3):
   start=time.perf_counter_ns();color(im,0);ms=(time.perf_counter_ns()-start)/1e6
   times.append([cat,f,trial,'colour',ms])
 for file,header,records in [('colour','category defect file method phase score x y hit pixels',rows),('colour_time','category file trial method ms',times)]:
  with open(file+'.csv','w',newline='') as out:
   w=csv.writer(out);w.writerow(header.split());w.writerows(records)
if __name__=='__main__':
 import sys
 run_color(sys.argv[1:] or ['carpet','grid','leather'])
