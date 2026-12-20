from study import *
def gray(im,k):
 y,x=phases[k]
 z=cv.resize(im[y:y+1020,x:x+1020],(255,255),interpolation=cv.INTER_AREA).astype('float32')
 mu,std=cv.meanStdDev(z)
 a=cv.blur(z,(9,9))[4:-4,4:-4]-float(mu.item())
 _,v,_,(i,j)=cv.minMaxLoc(a*a/(std.item()**2+4))
 return v,x+4*(i+4)+2,y+4*(j+4)+2
def run_control(cats):
 with open('control.csv','w',newline='') as out:
  w=csv.writer(out);w.writerow('category defect file method phase score x y hit pixels'.split())
  for x in json.load(open('samples.json'))['samples']:
   cat=x['category']['label']
   if cat not in cats or x['split']!='test':continue
   f=x['filepath'];label=x['defect']['label'];im=cv.imread(f,0)
   mask=cv.imread(x['defect_mask']['mask_path'],0) if label!='good' else np.zeros_like(im)
   for k in range(16):
    v,a,b=gray(im,k)
    w.writerow([cat,label,f,'gray',k,v,a,b,int(mask[b,a]>0),np.count_nonzero(mask)])
if __name__=='__main__':
 import sys
 run_control(sys.argv[1:] or ['carpet','grid','leather'])
