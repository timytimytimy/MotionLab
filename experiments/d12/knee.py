"""Refine the patellar branch on a separate knee axis."""
def refine(model,leg,unit,np,math):
    def curve(d):
        m,s=model(leg,unit+np.array([0,0,d,0]))
        c=m.getCoordinateSet().get('knee_angle_r')
        m.getCoordinateSet().get('hip_flexion_r').setValue(s,1.,False)
        paths=[m.getMuscles().get(n+'_r') for n in ('recfem','vasint','vaslat','vasmed')]
        rows=[]
        for a in range(141):
            c.setValue(s,math.radians(a),False)
            m.assemble(s)
            m.realizePosition(s)
            rows.append([u.computeMomentArm(s,c) for u in paths])
        return np.array(rows)
    return np.rint((curve(.02)-curve(-.02))/.04*1e6).astype(int).tolist()
