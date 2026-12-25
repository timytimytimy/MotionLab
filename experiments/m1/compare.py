"""Frame-joined regression. Never pad missing samples or turn failures into zeros."""
import json,sys,collections,itertools,math,statistics
from operator import itemgetter
def read(path):
    with open(path) as stream:
        yield from map(json.loads,stream)
def grip(row):
    return max([math.hypot(*c['forceN']) for c in row.get('grips',[]) if 'hand' in c['id']]+[0])
def rate(r):
    return (int(bool(r.get('error'))),int(r.get('unmet',0)>.1),int(bool(r['limited'])),int(grip(r)>550.00001))
data={}
for a,b in itertools.zip_longest(read(sys.argv[1]),read(sys.argv[2])):
    key=itemgetter('id','name','key','i')
    assert a and b and key(a)==key(b)
    d=data.setdefault(b['id'],dict(n=0,before=[0]*4,after=[0]*4,new=[0]*4,recovered=[0]*4,issues=collections.Counter(),diff=[],delta=[],status=collections.Counter()))
    d['n']+=1
    d['issues'].update(set(x['code'] for x in b['issues']))
    d['status'][b['validity']]+=1
    for j,(x,y) in enumerate(zip(rate(a),rate(b))):
        for k,v in zip(['before','after','new','recovered'],[x,y,y>x,x>y]):d[k][j]+=v
    if b['validity']=='experimental':assert not any(rate(b))
    if 'forces' in a and 'forces' in b:
        x,y=a['forces'],b['forces']
        assert len(x)==len(y) and all(math.isfinite(v) for v in x+y)
        d['diff'].append(sum(abs(l-r) for l,r in zip(x,y))/max(1,sum(abs(v) for v in x)))
        d['delta'].append(max(math.dist(v['momentNm'],b['net'][k]['momentNm']) for k,v in a['net'].items()))
    if len(b['parts'])>3:
        assert abs(sum(p['m'] for p in b['parts'][:-1])-b['kg'])<1e-6
assert sum(d['n'] for d in data.values())==6222
for k,d in data.items():
    for field in ('diff','delta'):
        vals=sorted(d.pop(field))
        d['paired']=len(vals)
        d[field+'P50_P95_max']=[round(x,7) for x in [statistics.median(vals),vals[math.ceil(.95*len(vals))-1],max(vals)]]
    print(k,d)
