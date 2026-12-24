"""Static preregistration on the V78 failures. No changes to forces, poses or contact."""
import sys,json,numpy as np,collections
from classify import matrix,feasible
mom={tuple(k[:4]):k[6] for k in map(json.loads,open(sys.argv[2]))}
wall=json.load(open(sys.argv[3]))
ids=json.loads(open(sys.argv[4]).readline())
def rebuild(x,delta):
 g=x['pitch'];p=g['pelvis'];h=x['scale']['torso'];flex=g.get('flex') or {}
 l=np.clip((np.degrees(g['pitch']-p)+flex.get('lumbar',0)+4)/4,0,10)
 t=np.clip(flex.get('thoracic',0)/6,0,3)
 i=min(9,int(l));j=min(2,int(t));u=l-i;v=t-j
 a=x['audit'];a['floor']=[0]*len(a['caps'])
 axes,M,b=matrix(a)
 b[-12:]+=delta
 M=np.pad(M,((0,1),(0,8)))
 b=np.r_[b,12000*2*np.pi*.1**2*.3303*h**3]
 n=len(ids)
 for m,(family,index,name,cap) in enumerate(wall['keys']):
    row=sum(f*np.array(wall['data'][idx][m]) for idx,f in zip([4*i+j+d for d in [0,1,4,5]],[(1-u)*(1-v),(1-u)*v,u*(1-v),u*v]))
    if index<0:
        k=n;n+=1
        cap=cap*x['kg']/(75.337*x['scale']['h'])
        M[-18:-1,k]=row[1::3]*h*cap
    else:
        k=ids.index('spine.%s.%s'%(family,index))
        cap=a['caps'][k]
    M[-1,k]=row[0]*h*cap
 return M,b
if __name__=='__main__':
 c=collections.defaultdict(collections.Counter)
 for x in map(json.loads,open(sys.argv[1])):
    if not x.get('audit'):continue
    k=tuple(x[j] for j in ('id','key','name','i'))
    M,b=rebuild(x,mom[k])
    ok=feasible(M,b);spine=feasible(M[-18:],b[-18:])
    c[x['id']].update(dict(total=1,now=ok,spine=spine))
    if x['name']=='standard' and x['key']=='base' and x['i'] in (8,30):print(k,ok,spine,flush=True)
 for k,v in c.items():print(k,dict(v))
