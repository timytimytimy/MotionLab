"""Finite difference native path length vs native moment arm."""
from reference import *
case=make(dict(thigh=1,hip=1,shin=1,h=1))
for k,axis in [('glmax1',0),('glmax3',1),('recfem',2),('gasmed',2),('gaslat',2)]:
 for f in [1,45,90,120,130,135,139]:
  q=[f,-20.,f,0]
  pose(case,q)
  length,arm=path(case,k,[axis])[:2]
  def l(d):
   p=q[:];p[axis]+=d
   pose(case,p)
   return path(case,k,[axis])[0]
  fd=(l(-.01)-l(.01))/math.radians(.02)
  print(k,f,round(length*1000,3),round(arm*1000,3),round(fd*1000,3),round((fd-arm)*1000,3))
