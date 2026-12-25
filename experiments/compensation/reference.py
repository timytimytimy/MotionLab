"""Fixed-capacity, symmetric squat bottom. Native OpenSim plus SciPy."""
import json,sys,runpy,math
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
trial=runpy.run_path(str(root/'balance/reference.py'))['trial']
sys.path.insert(0,str(root/'squat'))
from squat import Experiment

def pressure(scale):
    areas=np.pi*np.array([.06606,.01,.01])
    kkt=np.block([[np.diag([1600000,90000,120000]),areas[:,None]],[areas[None,:],np.zeros((1,1))]])
    return np.linalg.solve(kkt,[2400*scale,355*scale,317.5*scale,0])[-1]/1000

def check(row,data):
    results={}
    for mode in ('base','core','quad'):
        factor=.5 if mode=='core' else 1
        if mode!='quad':
            air=pressure(factor)
            e=Experiment(sys.argv[2],row['frame'],pressure=air)
            drive=e.balance(.05+.1*factor,0)
            assert drive is not None
            forces=e.read(e.s)
            back=(forces['longissimus']+forces['iliocostalis'])/2
            leg=trial(row,1,data,1)
        if mode=='core':
            results[mode]=dict(leg=leg,drive=drive,air=air,back=back)
            continue
        if mode=='quad':
            leg=trial(row,1,data,.6)
            drive,air,back=[results['base'][k] for k in ('drive','air','back')]
        results[mode]=dict(leg=leg,drive=drive,air=air,back=back)
    return {k:row[k] for k in ('rack','shin','balance','ds','db')}|results

data=json.load(sys.stdin)
for row in data['rows']:
    print(json.dumps(check(row,data)),flush=True)
