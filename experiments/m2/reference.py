"""Generate native geometry with flexion ranges extended only on a temporary model."""
import sys,json,math,numpy as np
sys.path.insert(0,'experiments/d13')
from hip import human,pose,path
from native import atlas
def make(scale):
    m,s,coords=human([scale[k] for k in ['thigh','hip','shin','h']])
    coords[0].setRangeMax(math.radians(155))
    if '--anterior' in sys.argv:
        for k in ['KnExt_at_fem_r','KnExtVL_at_fem_r']:
            m.getBodySet().get('femur_r').getWrapObjectSet().get(k).set_quadrant('+x')
        m.finalizeFromProperties()
    return m,m.initSystem(),coords
def sample(r,case):
    m,s,coords=case
    q=r['q']
    pose(case,q)
    def native(k,axes):
        u=m.getMuscles().get(k+'_r')
        return [u.getLength(s),*[u.computeMomentArm(s,coords[j]) for j in axes]]
    return {k:native(k,b['indices']) for b in atlas['blocks'] for k in b['names']}
if __name__=='__main__':
    cases={};cache={}
    with open(sys.argv[3],'w') as f:
        for line in open(sys.argv[2]):
            r=json.loads(line)
            if 'q' not in r:continue
            key=r['key']
            if key not in cases:cases[key]=make(r['scale'])
            a=(key,*np.round(r['q'],7))
            if a not in cache:cache[a]=sample(r,cases[key])
            f.write(json.dumps({**r,'native':cache[a]},separators=(',',':'))+'\n')
    print(len(cache),'distinct configurations')
