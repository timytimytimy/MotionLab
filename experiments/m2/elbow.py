"""Recompute elbow tangent positions with native OpenSim at non-grid angles."""
import sys,json,numpy as np,math
sys.path.insert(0,'experiments/d12')
from native import arm,model
def make(scale):
    m,s=model(arm,[scale[k] for k in ['upper','shoulder','lower','h']])
    c=m.getCoordinateSet().get('elbow_flexion')
    def at(a,k):
        c.setValue(s,math.radians(a),False)
        m.assemble(s)
        m.realizePosition(s)
        u=m.getMuscles().get(k)
        return u.getLength(s),u.computeMomentArm(s,c)
    radius=.0108*scale['upper']
    table={}
    for k in ['BIC_long','BIC_brevis']:
        lo,hi=0.,60.
        assert at(lo,k)[1]<radius<at(hi,k)[1]
        for j in range(32):
            mid=(lo+hi)/2
            if at(mid,k)[1]<radius:lo=mid
            else:hi=mid
        table[k]=(hi,at(hi,k)[0])
    neutral=at(0,'TRIlong')[0]
    def reference(a):
        raw=[at(a,k) for k in [*table,'TRIlong']]
        result=[]
        for i,(angle,L) in enumerate(table.values()):
            result.append((L+radius*math.radians(angle-a),radius) if a<angle else raw[i])
        r=.022*scale['lower']
        result.append((neutral+r*math.radians(a),-r))
        return raw,result
    return reference
cache={};errors=[]
for row in map(json.loads,open(sys.argv[2])):
    if 'angle' not in row:continue
    k=row['key']
    if k not in cache:cache[k]=make(row['scale'])
    refs=cache[k](row['angle'])
    obs=np.array(row['v'])
    assert obs[0,1]>0 and obs[1,1]>0 and obs[2,1]<0
    errors.append(1000*abs(obs-np.array(refs)))
print(len(errors),'frames, rows P95/max, columns raw and pulley (length mm, arm mm)')
v=np.percentile(errors,[95,100],axis=(0,2))
print(v)
assert v[1,1,1]<.5
