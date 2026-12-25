"""Generate OpenSim cross sections for E3. Run at repository root."""
from pathlib import Path
import tempfile, hashlib, gzip, math, sys, json
import opensim as os
os.Logger.setLevelString('error')
root=Path('src/biomechanics/human')
atlas=json.loads((root/'leg/physiology.json').read_text())
output={'source':{},'curves':[]}
def open_model(key,path):
    b=path.read_bytes()
    if path.suffix=='.gz': b=gzip.decompress(b)
    output['source'][key]=hashlib.sha256(b).hexdigest()
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/'body.osim'
        src.write_bytes(b)
        m=os.Model(str(src))
    return m,m.initSystem()
def scan(key,axis,limits,names,rest):
    coord=m.getCoordinateSet()
    c=coord.get(axis) if isinstance(axis,str) else coord.get(axis)
    for k,v in rest.items(): coord.get(k).setValue(s,math.radians(v),False)
    muscles=[m.getMuscles().get(n) for n in names]
    data=[]
    nominal=os.State(s)
    for degree in range(*limits):
        def project(deg):
            trial=os.State(nominal)
            c.setValue(trial,math.radians(deg),False)
            if key in ('scapula','cuff'):
                from scipy.optimize import least_squares
                import numpy as np
                unknown=[coord.get(i) for i in [6,7,8,9,11]]
                def residual(q):
                    for x,v in zip(unknown,q): x.setValue(trial,float(v),False)
                    m.realizePosition(trial)
                    return trial.getQErr().to_numpy().copy()
                seed=np.array([x.getValue(trial) for x in unknown])
                fit=least_squares(lambda q:np.r_[residual(q),1e-5*(q-seed)],seed,gtol=1e-13)
                assert np.linalg.norm(residual(fit.x))<1e-7
            else:
                m.assemble(trial,c,1e8)
            return trial
        state=project(degree)
        assert abs(c.getValue(state)-math.radians(degree))<1e-5,(key,degree,math.degrees(c.getValue(state)))
        if key=='scapula':
            # Differentiate along the AC-constrained manifold, including
            # the coupled clavicular coordinate speeds at unit upward rotation.
            lo,hi=project(degree-.05),project(degree+.05)
            for t in (lo,hi):m.realizePosition(t)
        m.realizeVelocity(state)
        def arm(x):
            return (x.getLength(lo)-x.getLength(hi))/(c.getValue(hi)-c.getValue(lo)) if key=='scapula' else x.computeMomentArm(state,c)
        data.append([degree]+[round(y,9) for x in muscles for y in [x.getLength(state),arm(x)]])
    output['curves'].append(dict(key=key,axis=c.getName(),rest=rest,names=names,data=data))
m,s=open_model('leg',Path(sys.argv[1]))
assert output['source']['leg']==atlas['sha256']
tendons={}
for name in [n for b in atlas['blocks'] for n in b['names']]:
    u=m.getMuscles().get(name+'_r')
    tendons[name]=[u.getMaxIsometricForce(),u.getTendonSlackLength(),u.getOptimalFiberLength(),u.getPennationAngleAtOptimalFiberLength()]
(root/'leg/tendons.json').write_text(json.dumps(dict(source=atlas['sha256'],paths=tendons),indent=1)+'\n')
for side in ('_r','_l'):
    names=[n+side for n in ['vasint','vaslat','vasmed','recfem','bflh','semiten']]
    scan('knee'+side,'knee_angle'+side,(80,141,2),names,{'hip_flexion'+side:110,'hip_adduction'+side:-20})
    scan('hip'+side,'hip_flexion'+side,(60,121,2),names[3:],{'knee_angle'+side:120})
m,s=open_model('bench',Path('vendor/opensim/bench.osim.gz'))
scan('scapula','scapula_upward_rot',(-8,33,2),['TrapeziusScapula_I','SerratusAnterior_I','Rhomboideus_I'],{'shoulder_elv':55})
scan('cuff','axial_rot',(-48,49,2),['Infraspinatus_S','Subscapularis_M','TeresMinor'],{'scapula_upward_rot':12})
m,s=open_model('spine',Path(sys.argv[3]))
c=m.getCoordinateSet().get(9+16*3)
assert output['source']['spine']=='b7c708228e8e9bc8d6e3ebae3d8a6d84ce058b503bebd3fc097486ac035394ac'
scan('upper','T1_T2_FE',(-4,5,1),['long_col_c1thx','long_col_c5thx','scalenus_post','IntIC_IS1_1_R'],{})
Path(sys.argv[2]).write_text(json.dumps(output))
