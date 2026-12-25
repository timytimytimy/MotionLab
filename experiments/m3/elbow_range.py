"""Re-sample elbow flexion through 160 degrees on a temporary model only."""
from transfer import *
from native import arm,model
def sample(scales):
    m,s=model(arm,scales)
    c=m.getCoordinateSet().get('elbow_flexion')
    c.setRangeMax(math.radians(160))
    s=m.initSystem();rows=[]
    for a in range(130,161,5):
        c.setValue(s,math.radians(a),False)
        m.assemble(s);m.realizePosition(s)
        assert abs(c.getValue(s)-math.radians(a))<1e-6
        rows.append([[u.getLength(s),u.computeMomentArm(s,c)] for u in
                     [m.getMuscles().get(n) for n in ('BIC_long','BIC_brevis','TRIlong')]])
    return np.array(rows)
unit=np.ones(4)
pack=lambda a:np.rint(np.asarray(a)*1e6).astype(int).tolist()
x=sample(unit)
print(x[:,:,:2].round(4))
g=pack([(sample(unit+d)-sample(unit-d))/.08 for d in np.eye(4)[1:]*.04])
json.dump(dict(elbow=pack(x),grad=g),open(sys.argv[2],'w'),separators=(',',':'))
