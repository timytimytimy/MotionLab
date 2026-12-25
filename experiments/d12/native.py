"""From repo root: python experiments/d12/native.py path/to/RajagopalLaiUhlrich2023.osim"""
import gzip, hashlib, itertools, json, math, sys, tempfile
from pathlib import Path
import numpy as np
import opensim as osim
osim.Logger.setLevelString('error')
dest = Path('src/biomechanics/human/leg')
atlas = json.loads((dest/'physiology.json').read_text())
leg = Path(sys.argv[1])
assert hashlib.sha256(leg.read_bytes()).hexdigest() == atlas['sha256']
temp = tempfile.TemporaryDirectory()
arm = Path(temp.name)/'shoulder.osim'
arm.write_bytes(gzip.decompress(Path('vendor/opensim/bench.osim.gz').read_bytes()))
blocks = atlas['blocks']
grids = [np.linspace(a, b, n) for (a,b,_), n in zip(atlas['grids'],[5,3,5,4])]
def factor(name, scales):
    long, pelvis, short, foot = scales
    return dict(pelvis=pelvis, femur=long, tibia=short, patella=short,
                torso=pelvis, scapula=pelvis, thorax=pelvis, clavicle=pelvis,
                humerus=long, radius=short, ulna=short).get(name.split('_')[0],foot)
def model(file, scales):
    m = osim.Model(str(file))
    for u in m.getMuscles():
        u.set_ignore_tendon_compliance(True)
        u.set_ignore_activation_dynamics(True)
    s = m.initSystem()
    ss = osim.ScaleSet()
    for x in m.getBodySet():
        sc = osim.Scale()
        sc.setApply(True)
        sc.setSegmentName(x.getName())
        sc.setScaleFactors(osim.Vec3(factor(x.getName(),scales)))
        ss.cloneAndAppend(sc)
    assert m.scale(s,ss,False,82.)
    s = m.initSystem()
    assert abs(m.getTotalMass(s)-82)<1e-6
    return m,s
def sample(scales, poses=None):
    m,s=model(leg,scales)
    coords=[m.getCoordinateSet().get(k+'_r') for k in ['hip_flexion','hip_adduction','knee_angle','ankle_angle']]
    points={}
    data=[]
    for block in blocks:
        axes=block['indices']
        rows=[]
        paths=[m.getMuscles().get(k+'_r') for k in block['names']]
        for u in paths:
            pts=u.getGeometryPath().getPathPointSet()
            points[u.getName()[:-2]]=[]
            for j in [0,pts.getSize()-1]:
                p=pts.get(j)
                loc=p.getLocation(s)
                points[u.getName()[:-2]].append([p.getParentFrame().getName(),*[round(loc.get(i),7) for i in range(3)]])
        for a in poses or itertools.product(*(grids[i] for i in axes)):
            q=a if poses else [dict(zip(axes,a)).get(i,0) for i in range(4)]
            if q[0]==120 and q[2]==140:q[2]=139
            for c,v in zip(coords,q):c.setValue(s,math.radians(v),False)
            m.assemble(s)
            m.realizePosition(s)
            rows.append([[u.getLength(s),*[u.computeMomentArm(s,coords[j]) for j in axes]] for u in paths])
        data.append(np.array(rows))
    return data,points
def elbow(scales):
    m,s=model(arm,scales)
    c=m.getCoordinateSet().get('elbow_flexion')
    rows=[]
    for a in range(0,131,5):
        c.setValue(s,math.radians(a),False)
        m.assemble(s)
        m.realizePosition(s)
        rows.append([[u.getLength(s),u.computeMomentArm(s,c)] for u in
                     [m.getMuscles().get(n) for n in ('BIC_long','BIC_brevis','TRIlong')]])
    return np.array(rows)
if __name__=="__main__":
    unit=np.ones(4)
    ref,points=sample(unit)
    e0=elbow(unit)
    grad=[]
    gradE=[]
    for i in range(1,4):
        print('Native scale axis',i,flush=True)
        d=np.eye(4)[i]*.04
        a,_=sample(unit+d)
        b,_=sample(unit-d)
        grad.append([(x-y)/.08 for x,y in zip(a,b)])
        gradE.append((elbow(unit+d)-elbow(unit-d))/.08)
    def pack(arr):return np.rint(np.asarray(arr)*1e6).astype(int).tolist()
    out=dict(source=atlas['sha256'],points=points,grids=[a.tolist() for a in grids],
             grad=pack(gradE),elbow=pack(e0),blocks=[pack(a) for a in zip(*grad)])
    from knee import refine
    out['patella']=refine(model,leg,unit,np,math)
    from scipy.interpolate import RegularGridInterpolator
    poses=[[73,-19,94,26],[101,-32,122,31],[60,-6,37,8],[6,-8,3,3],[82,-38,75,18]]
    baseline,_=sample(unit,poses)
    report={}
    for case,scales in [('similar',[1.06]*4),('mixed',[1.04,.96,.98,1.01]),('reverse',[.96,1.03,1.02,.99])]:
        native,actual=sample(scales,poses)
        delta=np.array(scales[1:])-scales[0]
        errors=[[],[]]
        for j,block in enumerate(blocks):
            axes=block['indices']
            grid=[grids[i] for i in axes]
            h=np.einsum('i,ijkl->jkl',delta,np.array(out['blocks'][j])*1e-6)
            adj=RegularGridInterpolator(grid,h.reshape(*map(len,grid),*h.shape[1:]))(np.array(poses)[:,axes])
            for col,name in enumerate(['recfem','vasint','vaslat','vasmed']):
                if name in block['names']:
                    adj[:,block['names'].index(name),1+axes.index(2)]=[out['patella'][q[2]][col]*1e-6*delta[1] for q in poses]
            err=abs(scales[0]*baseline[j]+adj-native[j])*1000
            for a,v in zip(errors,[err[:,:,0],err[:,:,1:]]):a.extend(v.ravel())
        e=abs(elbow(scales)-e0*scales[0]-np.einsum('i,ijkl->jkl',delta,gradE))*1000
        pointErr=max(abs(x-y*factor(b[0],scales)) for k,v in points.items() for a,b in zip(actual[k],v)
                     for x,y in zip(a[1:],b[1:]))
        values=[np.percentile(a,[50,95,100]).round(5).tolist() for a in [*errors,e[:,:,0],e[:,:,1]]]
        assert values[1][1]<.6 and values[1][2]<3 and values[0][2]<1 and values[3][2]<.1 and pointErr<1e-6
        print(case,values,pointErr,flush=True)
        report[case]=dict(scales=scales,mm=values,maxPointM=pointErr)
    (dest/'scaling.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    Path('experiments/d12/reference.json').write_text(json.dumps(dict(poses=poses,results=report),indent=2)+'\n')
