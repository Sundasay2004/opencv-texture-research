from color import *
def run_brightness(cats):
 with open('brightness.csv','w',newline='') as out:
  w=csv.writer(out);w.writerow('category defect file gain score x y hit'.split())
  for x in json.load(open('samples.json'))['samples']:
   cat=x['category']['label']
   if cat not in cats or x['split']!='test':continue
   f=x['filepath'];label=x['defect']['label'];im=cv.imread(f)
   mask=cv.imread(x['defect_mask']['mask_path'],0) if label!='good' else np.zeros(im.shape[:2],np.uint8)
   for gain in (1,1.25,1.5,1.75,2):
    v,a,b=color(cv.convertScaleAbs(im,alpha=gain),0)
    w.writerow([cat,label,f,gain,v,a,b,int(mask[b,a]>0)])
if __name__=='__main__':
 import sys
 run_brightness(sys.argv[1:] or ['carpet','grid','leather'])
