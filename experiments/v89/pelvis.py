import sys
sys.path.insert(0,'experiments/v88')
from anatomy import *
seed=1000*np.array(json.load(open('assets/body.json'))['axes']['thigh_l']['position'])
allpts=1000*verts('femur_l')
for border in [24,26,28,30,32]:
 points=allpts[np.linalg.norm(allpts-seed,axis=1)<border]
 fit=least_squares(lambda x:np.linalg.norm(points-x[:3],axis=1)-x[3],[*seed,23])
 print(border,len(points),fit.x,np.sqrt(np.mean(fit.fun**2)))
