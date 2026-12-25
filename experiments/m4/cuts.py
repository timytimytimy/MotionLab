"""Static feasibility sensitivity of the 17 independent sagittal cuts."""
import numpy as np,sys,json
from envelope import envelope
a=json.load(open(sys.argv[2]))
flat=np.zeros((44,len(a['keys'])*51))
for j,*v in a['sparse']:flat[:,j]=v
a['data']=flat.reshape(44,-1,51)
for r in map(json.loads,open(sys.argv[1])):
 if r['i'] not in (0,8,19,30):continue
 s=r['block'];p=r['pitch']
 u=np.clip((np.degrees(p['pitch']-p['pelvis'])+4)/4,0,10)
 i=min(9,int(u));u-=i
 arms=((1-u)*np.array(a['data'][4*i])+u*np.array(a['data'][4*i+4]))[:,::3]/1e6
 pre=envelope(s,slice(17))
 c=np.array(a['caps'])
 R=np.vstack([s['arms'],arms[2:]])
 C=np.r_[s['caps'],c[2:]]
 W=np.r_[s['floor'],c[2:]*0]
 def lp(M,t):
    return envelope(dict(arms=M,caps=C,floor=W,target=t),slice(None))
 post=lp(R,s['target'])
 B=np.array([np.r_[np.ones(5)/5,np.zeros(12)],np.r_[np.zeros(5),np.ones(12)/12]])
 print(r['id'],r['i'],pre,post,lp(R@B.T,B@s['target']))
