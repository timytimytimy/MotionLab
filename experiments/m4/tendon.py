"""Equivalent material lengths for equal-stress groups, from the TL and shoulder models."""
import sys,gzip,tempfile
sys.path.insert(0,'experiments/column')
from sample import *
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'arm.osim'
    p.write_bytes(gzip.decompress(Path('vendor/opensim/bench.osim.gz').read_bytes()))
    arm=o.Model(str(p));a=arm.initSystem()
    upper={m.getName():m for m in arm.getMuscles()}
    groups={'pectoralis_major_sternocostal':['PectoralisMajorThorax_I','PectoralisMajorThorax_M'],
        'pectoralis_major_clavicular':['PectoralisMajorClavicle_S'],'deltoid_anterior':['DeltoideusClavicle_A'],
        'deltoid_lateral':['DeltoideusScapula_M'],'coracobrachialis':['Coracobrachialis'],
        'deltoid_posterior':['DeltoideusScapula_P'],'latissimus_dorsi':['LatissimusDorsi_'+k for k in 'SMI'],
        'teres_major':['TeresMajor'],'biceps_brachii_long':['BIC_long'],'biceps_brachii_short':['BIC_brevis'],'triceps_long':['TRIlong']}
    for k in upper:
        if k.startswith(('Infraspinatus','Subscapularis','Supraspinatus','TeresMinor')):groups[k]=[k]
    def material(ms):
        w=np.array([m.getMaxIsometricForce() for m in ms])
        data=np.array([[m.getTendonSlackLength(),m.getOptimalFiberLength(),o.Millard2012EquilibriumMuscle.safeDownCast(m).getTendonForceLengthCurve().getStrainAtOneNormForce()] for m in ms])
        return np.average(data,axis=0,weights=w).round(8).tolist()
    props={k:material([upper[v] for v in ns]) for k,ns in groups.items()}
    for j in range(8):props['spine.'+str(j)]=material([m for m,i in muscles if i==j])
    for j,key in enumerate(('SerrAnt','trap_'),8):props['spine.'+str(j)]=material([m for m in model.getMuscles() if m.getName().startswith(key)])
    json.dump(props,open(sys.argv[2],'w'),separators=(',',':'))
