import sys,runpy,json,numpy as np
sys.path.insert(0,'experiments/sections')
ref=runpy.run_path('experiments/sections/reference.py')
legs=ref['legs']
def capture(frame,event,arg):
 if event=='return' and frame.f_code in [ref['run'].__code__,legs.solve.__code__]:cache[frame.f_code.co_name]=frame.f_locals.copy()
out=[]
for row in json.load(open('experiments/sections/v54.json')):
 cache={}
 sys.setprofile(capture)
 result=ref['run'](row)
 sys.setprofile(None)
 v=cache['run'];l=cache['solve']
 a=-l['arms'][0];y=l['caps']*l['r'].x;p=l['passive']
 F=v['forces'];groups=v['groups']
 out.append(dict(new=result['new'],hipAct=(a*y).tolist(),hipPass=(a*p).tolist(),momentsByGroup=[np.bincount(groups,weights=z*F).tolist() for z in v['A']],shearByGroup=[np.bincount(groups,weights=z*F).tolist() for z in v['ante'].T],passive=v['passive'].tolist(),air=(v['air']*.04251).tolist()))
json.dump(out,sys.stdout)
