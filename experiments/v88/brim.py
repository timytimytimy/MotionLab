"""Remove the second fixed brim point in a temporary native model only."""
from pathlib import Path
import tempfile,sys,json,numpy as np,xml.etree.ElementTree as ET
sys.path.insert(0,'experiments/v79')
from native_hip import make,pose,osim,atlas
def released(original):
 with tempfile.TemporaryDirectory() as td:
  f=Path(td)/'brim.osim'
  original[0].printToXML(str(f))
  tree=ET.parse(f)
  for key in ['iliacus','psoas']:
   muscle=tree.find('.//Millard2012EquilibriumMuscle[@name="'+key+'_r"]')
   path=muscle.find('.//PathPointSet/objects')
   assert len(path)==4
   path.remove(path[1])
   muscle.find('.//PathWrap/range').text='1 2'
   tree.find('.//WrapCylinder[@name="'+('PS' if key=='psoas' else 'IL')+'_at_brim_r"]/quadrant').text='all'
  tree.write(f,encoding='utf-8',xml_declaration=True)
  m=osim.Model(str(f))
  return m,m.initSystem(),[m.getCoordinateSet().get(k+'_r') for k in atlas['axes']]
if __name__=='__main__':
 scales={}
 for x in map(json.loads,open(sys.argv[2])):scales[x['key']]=x['scale']
 for key,scale in scales.items():
  case=make(scale);new=released(case)
  for a in range(-50,21,10):
   for x in range(0,156):
    q=[x,a,60,0];row=[]
    for src in [case,new]:
     pose(src,q)
     m,s,c=src
     for name in ['psoas','iliacus']:
      u=m.getMuscles().get(name+'_r')
      row.append([u.getLength(s),u.computeMomentArm(s,c[0])])
    print(json.dumps([key,scale,q,row]))
