from experiment import *
rows=[]
for rack,deg in [('high',33.4),('low',45.)]:
 f=profiles[rack]['frames'][36].copy()
 theta=(deg-f['pitch'])*rad
 x,y=f['x'],f['y']
 f.update(x=x*math.cos(theta)+y*math.sin(theta),y=y*math.cos(theta)-x*math.sin(theta),pitch=deg,hip=f['hip']+theta/rad)
 profiles[rack]['frames'].append(f)
 for i in [37,-1]:
  for p in (6,12):rows.append(static((rack,i,p,100,0,.15)))
write('edge',rows)
