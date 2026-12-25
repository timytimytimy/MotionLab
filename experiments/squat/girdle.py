"""Generate kinematics (never recruitment or activations) for fixed wrist, changing scapular target."""
from arm import *
def pose_at(key,ret):
 p=solveik(arms[key],ret)
 m=model();s=m.initSystem()
 for c,v in zip(m.getCoordinateSet(),p.q):c.setValue(s,v,False)
 m.assemble(s);m.realizePosition(s)
 pts=[dict(name=b.getName(),kg=b.getMass(),point=b.findStationLocationInGround(s,b.getMassCenter()).to_numpy().tolist()) for b in m.getBodySet() if b.getMass()>0]
 return dict(q=p.q.tolist(),bar=list(p.bar),gravity=pts)
if __name__=='__main__':
 poses={k:[pose_at(k,i) for i in range(-4,5)] for k in arms}
 Path('src/motions/squat/wasm/girdle.json').write_text(json.dumps(poses,separators=(',',':')))
