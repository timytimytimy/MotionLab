"""Join by trial, frame and physical inputs. Missing channels never count as zero."""
import collections,json,sys
def lines(p):return map(json.loads,open(p))
old,prior,new,oldnames,newnames,pt=sys.argv[1:7]
a,b=list(lines(oldnames)),list(lines(newnames))
refs=iter(lines(pt))
# Sum the new subdivisions back to their historical parent for the L1 metric.
start=sum(k.startswith('spine.') for k in a[0])
children=[i for i,j in json.load(open('src/biomechanics/human/fascicles.json'))['keys'] if j]
parents={k:k.rsplit('.',1)[0]+'.'+str(children[int(k.split('.')[-1])-start])
         for k in b[0] if k.startswith('spine.') and start<=int(k.split('.')[-1])<start+len(children)}
assert set(parents.values())<=set(a[0])
count=collections.defaultdict(collections.Counter)
worst=collections.Counter()
peaks={}
for u,v,w in zip(lines(old),lines(prior),lines(new),strict=True):
    m=w['id']
    for k in ('id','name','key','i','seconds','q','angle','parts','kg','points','scale','timing'):
        assert u.get(k)==v.get(k)==w.get(k),(m,k,w['name'],w['i'])
    j=int(m=='elbow-demo')
    def paths(keys,r):
        assert len(set(keys))==len(keys)
        return dict(zip(keys,r['forces'],strict=True))
    A,B,C=paths(a[j],u),paths(a[j],v),paths(b[j],w)
    if not j:
        for child,parent in parents.items():C[parent]+=C.pop(child)
    c=count[m]
    c['frames']+=1
    common=B.keys()&C.keys()
    c['diff']+=sum(abs(B[k]-C[k]) for k in common)
    c['ref']+=sum(abs(B[k]) for k in common)
    d,p,n=[r['unmet']>.1 for r in (u,v,w)]
    c.update(dict(default=d,size=p,current=n,new=n and not p,recovered=p and not n,
                  limited=bool(w['limited']),outside=w.get('bound',{'gap':0})['gap']>.1))
    if n:worst[w['worst']]+=1
    def check(key,value):peaks[key]=max(peaks.get(key,0),abs(value))
    check('delta-plate-N',v.get('plate',0)-w.get('plate',0))
    if j:continue
    native,raw=next(refs)
    for x,y in zip(native,w['l'][12],strict=True):check('PT-arm-mm',(x-y)*1000)
    for s in 'lr':
        check('transfer-Nm',w[s][1])
        check('equilibrium-N',w[s][11])
    if m=='squat' and w['key']=='long' and w['i']==18:
        print(w['name'],[(round(r['l'][3],1),round(r['l'][4],1),round(r['unmet'],2)) for r in [u,v,w]])
assert next(refs,None) is None and sum(c['frames'] for c in count.values())==6222
for m,c in count.items():
    c['L1%']=round(100*c.pop('diff')/c.pop('ref'),2)
    print(m,dict(c))
print(worst,peaks)
assert peaks['transfer-Nm']<1e-6 and peaks['equilibrium-N']<.01 and peaks['PT-arm-mm']<.01
