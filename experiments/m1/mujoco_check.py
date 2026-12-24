"""Independent free segment RNE and plane distances. No inverse contacts prescribed to MuJoCo."""
import sys,json,numpy as np,mujoco as mj
from itertools import groupby
def build(parts):
    bodies=''
    for p in parts:
        inertia=' '.join(str(max(i,1e-8)) for i in p['I'])
        bodies+=f'<body><freejoint/><inertial pos="0 0 0" mass="{p["m"]}" diaginertia="{inertia}"/></body>'
    bodies+='<body><freejoint/><geom type="sphere" size=".066" mass="1"/></body>'
    xml=f'<mujoco><compiler balanceinertia="true"/><option gravity="0 -9.81 0"/><worldbody><geom type="plane" quat="1 -1 0 0" size="2 2 .1"/>{bodies}</worldbody></mujoco>'
    return mj.MjModel.from_xml_string(xml)
cache={};stats={}
for (motion,key,name),rows in groupby(map(json.loads,open(sys.argv[1])),lambda r:(r['id'],r['key'],r['name'])):
    rows=list(rows)
    assert len(rows)==61
    parts=rows[0]['parts']
    full=len(parts)>3
    if (full,key) not in cache:cache[full,key]=build(parts)
    m=cache[full,key]; d=mj.MjData(m)
    if full: assert abs(sum(m.body_mass[1:-2])-rows[0]['kg'])<1e-8
    pos=np.array([[p['pos'] for p in r['parts']] for r in rows])
    time=np.array([r.get('seconds',i*(4 if full else 3)/60) for i,r in enumerate(rows)])
    assert np.ptp(np.diff(time))<1e-9
    acc=np.diff(pos,n=2,axis=0)/(time[1]-time[0])**2
    acc=np.pad(acc,((1,1),(0,0),(0,0)),mode='edge')
    count=stats.setdefault(motion,[0,0,0,0,0,0])
    for i,r in enumerate(rows):
        xyz=d.qpos.reshape(-1,7)
        xyz[:-1,:3]=pos[i]
        xyz[:-1,3:]=np.roll([p['q'] for p in r['parts']],1,axis=1)
        def distance(height,radius):
            xyz[-1,1]=height
            m.geom_size[1,0]=radius
            mj.mj_fwdPosition(m,d)
            return mj.mj_geomDistance(m,d,0,1,3,None)
        if full:
            y=r['points']['foot_l'][1]+(.376 if motion=='bench' else 0)
            gap=distance(y,.066*r['scale']['h'])
            assert abs(gap-y+.066*r['scale']['h'])<1e-8
            assert distance(y+.3,.066*r['scale']['h'])>.1
            plate=distance(pos[i,-1,1]+(.376 if motion=='bench' else 0),.225)
            count[1]+=int(abs(gap)>.002)
            count[2]+=int(bool(r.get('plate',0)>.01 and plate>.002))
        mj.mj_forward(m,d)
        d.qacc.reshape(-1,6)[:-1,:3]=acc[i]
        out=np.zeros(m.nv)
        mj.mj_rne(m,d,1,out)
        net=out.reshape(-1,6)[:-1,:3].sum(0)
        count[0]+=1
        if full and (not r.get('contacts') or r.get('error')):continue
        obs=sum(np.array(c['forceN']) for c in r['contacts'])+[0,r['plate'],0] if full else r['net']['forearm_l']['forceN']
        count[3]+=1
        count[4]=max(count[4],float(np.linalg.norm(net-obs)))
        count[5]+=int(any(np.linalg.norm(c['forceN'])>550 for c in r.get('grips',[]) if 'hand' in c['id']))
print('frames / ankle gap / plate gap / compared / max N / >550N',stats)
assert all(s[4]<1e-4 for s in stats.values())
