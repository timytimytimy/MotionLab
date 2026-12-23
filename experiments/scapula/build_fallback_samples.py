"""Generate versioned full-precision knots for the browser fallback."""
import json,sys,copy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from validate_clips import initialize,solve
from bench_clips import Paths, channels, adaptive, ABS, STEPS

def run(root, saved=None):
    paths=Paths()
    dest=Path(__file__).resolve().parents[2]/'src/motions/bench/fallback-knots.json'
    output={}
    base=paths.get(preset='optimal')['parameters']
    presets=['optimal','wide','narrow','tucked','open','wrist','still','neutralScapula','greedy','reference']
    cases={key:paths.get(preset=key)['parameters'] for key in presets}
    for k,axis in dict(grip=[46,52,56,60,64,68,72,74,78,80,82],flare=[45,55,60,65,70,72,77],
                       retract=[-15,-10,-5,0,5,8,12,15,20],travel=[0,3,8,10],
                       palm=[8,15,25,30,35],touch=[12,16,19,23],stop=[5,10,15]).items():
        for v in axis:
            p=copy.deepcopy(base)
            if k in p:p[k]=v
            else:
                for s in 'lr':p[s][k]=v
            cases[f'{k}-{v}']=p
    try:
        with ProcessPoolExecutor(max_workers=5, initializer=initialize, initargs=(root,)) as pool:
            for name,p in cases.items():
                source=saved/(name+'.json') if saved else None
                reference=json.loads(source.read_text()) if source and source.exists() else None
                q=paths.get(parameters=p)['queries']
                samples={}
                def evaluate(indices):
                    rows=[reference[i] for i in indices] if reference else list(pool.map(solve,[q[i] for i in indices]))
                    result=[channels(r) for r in rows]
                    samples.update(zip(indices,result))
                    return result
                *_,(_,ids,done)=adaptive(STEPS,evaluate,ABS)
                data=dict(parameters=p,points=[[i,None if samples[i] is None else [round(x,6) for x in samples[i]]] for i in ids])
                output[name]=data
                print(name,len(ids),sum(r is None for r in samples.values()),flush=True)
        dest.write_text('[\n'+',\n'.join(json.dumps(output[k],separators=(',',':'),allow_nan=False) for k in sorted(output))+'\n]\n')
    finally:
        paths.close()

if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]) if len(sys.argv)>2 else None)
