"""Check model capacity against the nominal working loads, independent of UI weight."""
import json, subprocess, sys
from pathlib import Path
from strength import upstream, HERE, osIM, fit, new_model, prepare, conic, replay, stronger

def check(root):
    api,_=upstream(root)
    osIM.Logger.setLevelString('error')
    frames=json.loads(subprocess.check_output(['node',str(HERE/'render_frames.mjs'),'core','0']))
    poses=list(fit(new_model(root),[dict(f,elevation_shift=-5) for f in frames
        if f['retract'] in [0,10]],adapt_reach=True))
    assert len(poses)==24
    for kg in range(80,201,10):
        scale=kg/100*2.5
        demands=[]
        for f in prepare(new_model(root),api,poses,kg):
            model=stronger(f,scale)
            need=conic(model,demand=True)
            assert need<=1,(kg,need)
            replay(model,conic(model))
            demands.append(need)
        print(kg,scale,len(demands),max(demands),flush=True)

if __name__=='__main__':check(Path(sys.argv[1]).resolve())
