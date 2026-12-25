"""Run from repository root. Pass poses JSONL and optional GroundLink folders."""
from pathlib import Path
import sys
sys.path.insert(0,'experiments/v59')
exec(Path('experiments/v59/reference.py').read_text().split('rows=list(map')[0])
from scipy.signal import find_peaks
from scipy.optimize import minimize
rows=list(map(json.loads,open(sys.argv[1])))
for start in range(0,len(rows),101):
    seq=rows[start:start+101]
    name=seq[0]['id']
    event=seq[0]['event']
    v=verify(seq,2)
    fy=v[:,:,4].sum(1)-[r['plate'] for r in seq]
    y=np.array([r['point'][1] for r in seq])
    speed=np.gradient(y,.04)
    # Separate inverse check at shoulder or trunk, symmetric bar, no bench contact on arm.
    key='upper_arm_l' if name=='bench' else 'spine_01'
    m=[]; fatigue=np.zeros(2); history=[]
    for i,r in enumerate(seq):
        cut=np.array(r['j'][key])
        moment=np.zeros(3)
        for b,w in zip(r['parts'],v[i]):
            k=b['name']
            if k=='bar':
                w=w.copy()
                w[4]-=r['plate']
                pos=np.array(b['pos'])
                if name=='bench':
                    pos[0]=r['point'][0]+r['grip']/200
                    w*=.5
            elif (key=='upper_arm_l' and k in ('upper_arm_l','forearm_l','hand_l')) or (key=='spine_01' and k.startswith(('spine','neck','hand','upper_arm','forearm'))):
                pos=np.array(b['pos'])
            else: continue
            moment+=w[:3]+np.cross(pos-cut,w[3:])
        m.append(moment)
        # Two-synergist pilot, unconstrained required drive, no prediction of individual muscle force.
        cap=np.array([180.,130.])*(1-fatigue)
        demand=np.linalg.norm(moment)
        a=minimize(lambda x:x@x,[.5,.5],constraints={'type':'eq','fun':lambda x:cap@x-demand},method='SLSQP')
        assert abs(cap@a.x-demand)<1e-4
        history.append(max(a.x))
        u=np.clip(a.x,0,1)
        fatigue+=.04*(.065*u**2*(1-fatigue)-.035*(1-u)*fatigue)
        print(json.dumps(dict(id=name,event=event,i=i,w=v[i].tolist(),speed=speed[i],moment=moment.tolist())))
    print(name,event,'F50',round(fy[50]),'peakF',round(max(fy)),'Mxyz@event',np.round(m[66 if name=='bench' else 50 if name=='squat' else 20],1),'peak drive',round(max(history),3),'speed max/min frames',find_peaks(speed,prominence=.01)[0],find_peaks(-speed,prominence=.01)[0],file=sys.stderr)
if len(sys.argv)>2:
    from ground import read,reference
    for folder in sys.argv[2:]:
        for j,file in enumerate(sorted(Path(folder).glob('*squat*.c3d'))):
            mass,pos,F=read(str(file),5)
            if not j:
                BW=F.mean(0)[2]
                continue
            pred=reference(mass*BW/(mass.sum()*9.81),pos)[:,2]
            troughs=find_peaks(-pos[:,0,2],prominence=.14,distance=250)[0]
            idx=np.unique([i+k-1 for i in troughs for k in range(-50,51) if 0<i+k<len(F)-1])
            ref=F[1:-1,2][idx]
            print(file.stem,'bottom ±200 ms',len(troughs),'RMSE N',round(np.mean((pred[idx]-ref)**2)**.5,2),'static',round(np.mean((BW-ref)**2)**.5,2),'BW measured/predicted',np.round([ref.mean()/BW,pred[idx].mean()/BW],3),file=sys.stderr)
