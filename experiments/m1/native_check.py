"""Run from root with model path and exported path table. Left pose mirrored to reference right leg."""
import sys,json,math,numpy as np
sys.path.insert(0,'experiments/d13')
from hip import human,pose,path
from native import arm,model
cases={}
groups={}
rejected={}
for line in open(sys.argv[2]):
    r=json.loads(line)
    leg='q' in r
    key=(r['key'],leg)
    if key not in cases:
        scale=r['scale']
        if leg:
            cases[key]=human([scale[k] for k in ['thigh','hip','shin','h']])
        else:
            m,s=model(arm,[scale[k] for k in ['upper','shoulder','lower','h']])
            cases[key]=(m,s,m.getCoordinateSet().get('elbow_flexion'))
    if leg:
        case=cases[key]
        try: pose(case,r['q'])
        except AssertionError:
            rejected[r['id']]=rejected.get(r['id'],0)+1
            continue
        native=[path(case,k,[j])[:2] for k,j in [('glmax1',0),('recfem',2),('vaslat',2)]]
    else:
        m,s,c=cases[key]
        c.setValue(s,math.radians(r['angle']),False)
        m.assemble(s)
        m.realizePosition(s)
        native=[[u.getLength(s),u.computeMomentArm(s,c)] for u in
                [m.getMuscles().get(k) for k in ('BIC_long','BIC_brevis','TRIlong')]]
    err=1000*np.abs(np.array(native)-np.array(r['v']))
    assert np.isfinite(err).all()
    if err.max()>5: print('outside 5 mm screening',r['id'],r['name'],r['key'],r['i'],r.get('q'),np.unravel_index(err.argmax(),err.shape),round(float(err.max()),3))
    groups.setdefault(r['id'],[]).append(err)
for k,v in groups.items():
    print(k,len(v),'mm length/arm p95 max',np.round(np.percentile(v,[95,100],axis=(0,1)),4).tolist())
print('assembly outside native domain',rejected)
