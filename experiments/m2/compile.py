"""Extract segment transforms, anatomical landmarks and obstacles. No trial data."""
import sys,json,numpy as np,xml.etree.ElementTree as ET
sys.path.insert(0,'experiments/d13')
from hip import human,pose,atlas
root=ET.parse(sys.argv[1])
def transform(case,b,parent):
    m,s,_=case
    get=m.getBodySet().get
    x=get(b).findTransformBetween(s,get(parent))
    return np.array([[x.R().get(i,j) for j in range(3)]+[x.p().get(i)] for i in range(3)])
def sample(case,idx,lo,hi,bodies,parent):
    rows=[]
    for a in range(lo,hi+1):
        q=[0.]*4
        q[idx]=a
        pose(case,q)
        rows.append([transform(case,b,parent) for b in bodies])
    return np.array(rows)
def extract():
    case=human([1]*4)
    m,s,_=case
    pose(case,[0]*4)
    hip=transform(case,'pelvis','femur_r')[:,3].round(9).tolist()
    paths={};wraps={}
    for b in atlas['blocks']:
        for k in b['names']:
            x=root.find(f".//*[@name='{k}_r']")
            pts=[[p.findtext('socket_parent_frame').split('/')[-1],*map(float,p.findtext('location').split())] for p in x.findall('.//PathPoint')]
            names=[a.findtext('wrap_object') for a in x.findall('.//PathWrap')]
            paths[k]=[pts,names,b['indices']]
            for name in names:
                for body in root.findall('.//Body'):
                    ob=body.find(f"./WrapObjectSet/objects/WrapCylinder[@name='{name}']")
                    if ob is None:continue
                    owner=body.get('name')
                    frame=m.getBodySet().get(owner).getWrapObjectSet().get(name).getTransform()
                    wraps[name]=dict(bone=owner,r=float(ob.findtext('radius')),height=float(ob.findtext('length')),
                      p=[frame.p().get(i) for i in range(3)],axis=[frame.R().get(i,2) for i in range(3)],quadrant=ob.findtext('quadrant'))
                assert name in wraps
    out=dict(sha=atlas['sha256'],hip=hip,paths=paths,wraps=wraps)
    # Frames have parent-scaled + child-scaled translations. Recover each contribution separately.
    alt=human([1,1,1.1,1])
    for key,args in [('knee',(2,0,140,['tibia_r','patella_r'],'femur_r')),('ankle',(3,-20,50,['calcn_r','toes_r'],'tibia_r'))]:
        y=sample(case,*args);z=sample(alt,*args)
        assert np.max(abs(y[...,:3]-z[...,:3]))<1e-7
        a=np.concatenate([y,(z[...,3:]-y[...,3:])*10],axis=-1)
        out[key]=a.reshape(len(a),-1).round(10).tolist()
    return out
if __name__=='__main__':
    open(sys.argv[2],'w').write(json.dumps(extract(),separators=(',',':'))+'\n')
