"""Frame-aligned V70 comparison. Unmatched anatomical paths stay out of the L1 metric."""
import collections,json,sys,itertools,re,numpy as np
old,new,oldnames,newnames,pt=sys.argv[1:6]
def lines(p):return map(json.loads,open(p))
def normalize(name):
    wrist=['flexor_carpi_radialis','flexor_carpi_ulnaris','extensor_carpi_radialis','extensor_carpi_ulnaris','finger_flexors','extensor_digitorum']
    if '.wrist' in name:return name[:2]+wrist[int(name[-1])]
    return re.sub(r'(subscapularis|supraspinatus|infraspinatus)_.$',r'\1',name.lower())
def labels(p):return [[normalize(n) for n in group] for group in lines(p)]
a,b=labels(oldnames),labels(newnames)
def collapse(keys,row):
    out=collections.defaultdict(float)
    for k,v in zip(keys,row['forces'],strict=True):out[k]+=v
    return out
for x,y in zip(a,b,strict=True):
    print('unique V70, V71',set(x)-set(y),set(y)-set(x))
refs=iter(lines(pt))
count=collections.Counter()
stats=collections.defaultdict(list)
records=collections.defaultdict(list)
peak=[]
for u,v in zip(lines(old),lines(new),strict=True):
    m=v['id']
    for k in ('id','name','key','i','seconds','q','angle','parts','kg','points','scale','timing'):
        assert u.get(k)==v.get(k),(m,k,v['name'],v['i'])
    count[m]+=1
    j=int(m=='elbow-demo')
    A=collapse(a[j],u)
    B=collapse(b[j],v)
    common=A.keys()&B.keys()
    diff=sum(abs(A[k]-B[k]) for k in common)
    base=sum(abs(A[k]) for k in common)
    records[m].append((diff,base,u['unmet'],v['unmet'],len(v['limited']),A.get('l.vaslat',0),B.get('l.vaslat',0),
                        abs(u.get('plate',0)-v.get('plate',0)),int(v['unmet']>.1)))
    if v['unmet']>.1:stats[m+'-deficits'].append(v['worst'])
    if j:continue
    native,raw=next(refs)
    err=max(abs(x-y)*1000 for x,y in zip(native,v['l'][12],strict=True))
    stats['PT-arm-mm'].append(err)
    for s in 'lr':
        p=v[s]
        stats['transfer-Nm'].append(abs(p[1]))
        stats['equilibrium-N'].append(p[11])
        if p[0] is not None:stats['ratio'].append(p[0])
        stats['VL-strain'].append(p[7])
    if m=='squat':
        peak.append((A['l.vaslat'],v['key'],v['name'],v['i'],v['q'][2],u['net']['shin_l']['extensionNm'],v['l'][:12],
                     [round(A['l.'+n],2) for n in ('recfem','vasint','vaslat','vasmed')],
                     [round(B['l.'+n],2) for n in ('recfem','vasint','vaslat','vasmed')],u['validity'],v['validity'],v['issues']))
assert next(refs,None) is None and sum(count.values())==6222
print('V70 peak',max(peak))
for m,rows in records.items():
    diff,base,oldgap,gap,limited,oldvl,vl,plate,bad=np.asarray(rows).T
    print(m,count[m],'L1%',round(100*sum(diff)/sum(base),2),'peakVL',round(max(oldvl),2),round(max(vl),2),'max plate change',max(plate),
          'max deficit',max(gap),'old/new failures',sum(oldgap>.1),sum(bad),'limited',sum(limited>0))
for k,v in stats.items():
    if k.endswith('-deficits'):print(k,collections.Counter(v))
    else:print(k,len(v),np.percentile(v,[0,50,95,100]))
assert max(stats['transfer-Nm'])<1e-6 and max(stats['equilibrium-N'])<.01
assert max(stats['PT-arm-mm'])<.01
if '--reference' in sys.argv:
    assert all(r[3]<=.1 and r[4]==0 for rows in records.values() for r in rows)
