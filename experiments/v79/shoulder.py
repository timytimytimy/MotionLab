"""Covariance and equilibrium checks of the thoracic load transfer in the material frame."""
import numpy as np,json,sys
def patches(d,F,M,h,new):
    u,v=d.T
    axis=d[-1]-d[0]
    dist=d@axis/np.linalg.norm(axis) if new else v
    w=np.exp(-.5*(dist/(.105*h if new else .105))**2);w/=sum(w)
    r=.085*h if new else .085
    if new:
        # Independent dense minimum complementary energy solve with three constraints.
        B=np.zeros((3,3*len(w)))
        B[0,0::3]=B[1,1::3]=B[2,2::3]=1
        B[2,0::3]=-v;B[2,1::3]=u
        D=np.outer(w,[1,1,r*r]).ravel()
        p=(D*(B.T@np.linalg.solve((B*D)@B.T,[*F,M]))).reshape(-1,3)
    else:
        mean=w@u
        k=(M-F[1]*mean)/(w@((u-mean)**2)+r*r)
        p=np.c_[w*F[0],w*(F[1]+(u-mean)*k),w*k*r*r]
    p[:,2]+=u*p[:,1]-(v*p[:,0] if new else 0)
    total=p[::-1].cumsum(axis=0)[::-1]
    assert np.max(abs(total[0]-[*F,M]))<1e-8
    return total[:,2]-u*total[:,1]+v*total[:,0]
def geometry(r):
    g=r['pitch'];p=g['pelvis'];h=r['scale']['torso']
    flex=g.get('flex') or {}
    l=np.clip((np.degrees(g['pitch']-p)+flex.get('lumbar',0)+4)/4,0,10)
    t=np.clip(flex.get('thoracic',0)/6,0,3)
    i=min(9,int(l));j=min(2,int(t));u=l-i;v=t-j
    c=np.array([[1-u,u]])@atlas[i:i+2,j:j+2].reshape(2,-1)
    xy=((1-v)*c.reshape(2,-1)[0]+v*c.reshape(2,-1)[1]).reshape(17,6)[:,:2]
    R=np.array([[np.cos(p),np.sin(p)],[-np.sin(p),np.cos(p)]])
    hip=np.array(r['parts'][0]['pos'])[[2,1]]
    return hip+h*xy@R.T
def transfer(r):
    # The upper arm and grip resultant is the difference of adjacent cuts
    # after removing the intervening coarse body. The caller supplies inertial loads.
    P=r['points']
    shoulder=np.array(P['upper_arm_l'])[[2,1]]
    return geometry(r)[5:]-shoulder
atlas=np.array(json.load(open('src/biomechanics/human/column.json'))['data'])[:,:102].reshape(11,4,102)
if __name__=='__main__':
 R=np.array([[0,-1],[1,0]])
 for r in map(json.loads,open(sys.argv[1])):
    if r['i'] not in (8,30) or r['key']!='base' or r['name']!='standard':continue
    D=transfer(r)
    # Frozen synthetic wrench for a pure frame-change test.
    F=np.array([0,981]);M=0.
    for new in (False,True):
        a=patches(D,F,M,1,new);b=patches(D@R.T,R@F,M,1,new)
        print(r['id'],r['i'],new,'rotation discrepancy Nm',max(abs(a-b)),'T9/T10',a[3])
