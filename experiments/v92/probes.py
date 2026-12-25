"""Use the V91 geometry independently of recruitment. Run at repo root with RLU as argv[1]."""
import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,'experiments/v91')
from pilot import make,released,osim,endpoints
from tangents import route
from functools import lru_cache

ref=json.loads(Path('experiments/v92/anchors.json').read_text())
ef=ref['efov']
names=list(ef['lengthCmSD'])
@lru_cache(None)
def build(thigh,hip,shin,h):
    m,s,c=released(make(dict(thigh=thigh,hip=hip,shin=shin,h=h)))
    c[0].setRangeMax(np.deg2rad(156))
    c[1].setRangeMin(np.deg2rad(-51))
    return m,m.initSystem(),c

def observe(q,scale=(1,1,1,1),rest=True):
    case=build(*scale)
    m,s,c=case
    for coord,v in zip(c,q):coord.setValue(s,np.deg2rad(v),False)
    m.realizePosition(s)
    assert max(abs(np.rad2deg(coord.getValue(s))-v) for coord,v in zip(c,q))<.001
    out=[]
    for key in names:
        u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(key+'_r'))
        l,arm=route(case,u,key,scale)
        if rest:
            idle=endpoints(u,l)[0]
            direct=u.getLength(s)
            out.append([l,arm,idle,direct,-u.computeMomentArm(s,c[0]),endpoints(u,direct)[0]])
        else:out.append([l,arm])
    return np.array(out)

def test():
    # Match the measured mean height with uniform scaling of the editor skeleton.
    s=ef['heightM']/1.7167080715298653
    data=[observe([h,0,k,0],(s,)*4) for h,k in ef['anglesDeg']]
    a=np.stack(data)
    for i,n in enumerate(names):
        y,sd=np.array(ef['lengthCmSD'][n]).T
        x=a[:,i,0]*100
        assert np.isfinite(x).all()
        print('EFOV',n,'pred cm',x.round(2),'MAE cm',round(abs(x-y).mean(),2),'within SD',sum(abs(x-y)<=sd))
        chord=a[:,i,3]*1000
        print('no hip guide excursion mm',(chord[3:]-chord[:3]).round(2))
        print('excursion mm',((x[3:]-x[:3])*10).round(2),((y[3:]-y[:3])*10).round(2))
    p=ref['passive']
    for h in p['hipDeg']:
        for k in p['kneeDeg']:
            y=np.exp(np.deg2rad(p['betaProx']*(h-p['alphaDeg'])-p['betaDist']*k))
            u=observe([h,0,k,0])
            print('no hip guide',h,k,round(u[:,4]@u[:,5],3))
            print('passive',h,k,'Nm reference, model',round(y,3),round(u[:,1]@u[:,2],3))
    for h in [0,30,35,60,85,90,110,130]:
        x=observe([h,0,90,0])
        print('arms mm',h,(1000*x[:,1]).round(2),'unmodified',(1000*x[:,4]).round(2))
def audit(src,dest):
    with open(dest,'w') as f:
        for x in map(json.loads,open(src)):
            if x['id'] not in ('deadlift','sumo-deadlift'):continue
            q=x['q']
            scale=tuple(x['scale'][k] for k in ['thigh','hip','shin','h'])
            a=observe(q,scale,False)
            assert np.isfinite(a).all()
            print(json.dumps([x['id'],x['key'],x['name'],x['i'],a.tolist()]),file=f)
if __name__=='__main__':
    test()
    if len(sys.argv)>2:audit(sys.argv[2],sys.argv[3])
