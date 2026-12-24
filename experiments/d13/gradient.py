import numpy as np,sys,json
from pathlib import Path
from hip import human,table
grid=[[110,120,130,140,145],[-50,-32.5,-15,2.5,20],[0,35,70,105,135]]
def calc(scale):return table(human(scale),grid)
out=[]
for k in [1,2]:
    d=np.eye(4)[k]*.04
    a,b=calc(1+d),calc(1-d)
    result=[]
    for j,(x,y) in enumerate(zip(a,b)):
        result.append(np.rint((x-y)/.08*np.array([1e5]+[1e6]*(j+2)+[1,1])).astype(int)[..., :-2].flatten().tolist())
    out.append(result)
    print(k,flush=True)
Path(sys.argv[2]).write_text(json.dumps(dict(grid=grid,data=out),separators=(',',':'))+'\n')
