"""Feed apparent loads independently into native OpenSim shoulder model."""
import sys,json,numpy as np
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'squat'))
from arm import solve
poses=json.load(open('src/motions/squat/wasm/setup.json'))['poses']
spec=json.load(open('src/motions/bench/wasm/model.json'))['muscles']
names=json.load(open('src/biomechanics/human/trunk-groups.json'))[5:]
for line in sys.stdin:
    data=json.loads(line)
    if data['loss']!=.2: continue
    rack=data['rack']
    pose=SimpleNamespace(**poses[rack])
    for i in [0,8,15,20,25,40]:
        row=data['rows'][i]
        a=np.radians(row['pitch'])
        R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)],[0,0]])
        f=-np.array(row['acceleration'])-[0,9.81]
        weight=-100*f[0,1]
        hand=weight*500/121000
        result=solve(pose,row['pitch'],hand,.01*(weight-2*hand),R@f[2],R@f[0]/(-f[0,1]))
        sums=[sum(result[n] for n in spec if n.startswith(tuple(g.split()))) for _,_,g in names]
        print(json.dumps([rack,i,sums]),flush=True)
