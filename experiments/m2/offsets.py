"""Transverse insertion offsets in the humerus frame of the shipped shoulder model."""
import sys,json,numpy as np
sys.path.insert(0,'experiments/d12')
from native import arm,osim
model=osim.Model(str(arm))
s=model.initSystem()
e=model.getJointSet().get('elbow').getParentFrame().findTransformInBaseFrame().p().to_numpy()
down=e/np.linalg.norm(e)
side=np.cross([1,0,0],down)*-1
side/=np.linalg.norm(side)
front=np.cross(side,down)
names={'pectoralis_major_sternocostal':['PectoralisMajorThorax_I','PectoralisMajorThorax_M'],
       'pectoralis_major_clavicular':['PectoralisMajorClavicle_S'],
       'deltoid_anterior':['DeltoideusClavicle_A'],'deltoid_posterior':['DeltoideusScapula_P'],
       'deltoid_lateral':['DeltoideusScapula_M'],'coracobrachialis':['Coracobrachialis'],
       'teres_major':['TeresMajor'],'latissimus_dorsi':['LatissimusDorsi_'+k for k in 'SMI']}
def attachment(k):
    pts=model.getMuscles().get(k).getGeometryPath().getPathPointSet()
    p=next(pts.get(i) for i in range(pts.getSize()) if pts.get(i).getParentFrame().getName()=='humerus')
    return p.getLocation(s).to_numpy()
print(json.dumps({k:(np.array([front,side])@np.mean(list(map(attachment,v)),axis=0)).round(8).tolist() for k,v in names.items()}))
