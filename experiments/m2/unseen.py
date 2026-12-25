"""Fixed before comparing. New proportions, no action identifiers or interpolation grid points."""
import numpy as np,json
gen=np.random.default_rng(20261224)
for k in range(5):
    scale=dict(zip(['thigh','hip','shin','h'],gen.uniform(.96,1.04,4)))
    for i in range(48):
        q=gen.uniform([-9,-39,1,-11],[141,9,139,41])
        print(json.dumps(dict(id='unseen',key=str(k),name='sample',i=i,scale=scale,q=q.tolist())))
