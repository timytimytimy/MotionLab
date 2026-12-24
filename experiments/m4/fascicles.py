"""Preserve individual interlevel paths. Split only pools with distinct normalized moments."""
import sys
sys.path.insert(0,'experiments/column')
from sample import *
from envelope import envelope
# Split pooled columns into their original anatomical contributors while
# keeping the path index of each parent constant for historical comparisons.
def read():
    pools={}
    origins=[pos(f) for f in frames]
    for m,g in muscles:
        if g==6:continue # handled by signed rib paths
        path=m.getGeometryPath().getCurrentPath(state)
        p=[path.get(i) for i in range(path.getSize())]
        nodes=[(level(x.getParentFrame().findBaseFrame().getName()),x.getLocationInGround(state).to_numpy().copy()) for x in p]
        mask=0; row=np.zeros((17,3))
        for (k,a),(l,b) in zip(nodes,nodes[1:]):
            if k>l:k,l,a,b=l,k,b,a
            u=(a-b)/np.linalg.norm(a-b)
            for i,h in enumerate(cuts):
                if k<h<=l:
                    mask|=1<<i
                    x,y=b[:2]-origins[i]
                    row[i]+=[x*u[1]-y*u[0],*u[:2]]
        if mask:pools.setdefault((g,mask),[]).append((m.getMaxIsometricForce(),row))
    return list(v for k,v in sorted(pools.items()))
if __name__=='__main__':
    groups,c,f,w=sample(0,0)
    mapping=[i for i,g in enumerate(groups) if g!=6]
    pools=read()
    assert len(mapping)==len(pools)
    split={}
    for i,parts in zip(mapping,pools):
        assert np.isclose(sum(x for x,_ in parts),c[i])
        if len(parts)<=2:continue
        # Mirror bundles have identical sagittal loads. Keep mirrored activations paired.
        bins={}
        for j,(_,r) in enumerate(parts):bins.setdefault(tuple(np.round(r.flatten(),6)),[]).append(j)
        if len(bins)>1:split[i]=list(bins.values())
    print('split',[(groups[i],i,len(s)) for i,s in split.items()])
    for x in map(json.loads,open(sys.argv[2])):
        if x['i'] not in (8,19,30) or x['id']=='bench':continue
        g=x['pitch']
        sample(np.degrees(g['pitch']-g['pelvis']),0)
        s=x['block']
        a=envelope(s,slice(17))
        for i,parts in zip(mapping,read()):
            if i not in split:continue
            for j,ids in enumerate(split[i]):
                cap=sum(parts[k][0] for k in ids)
                arm=sum(parts[k][0]*parts[k][1][:,0] for k in ids)/cap
                for field,value in zip(('arms','caps','floor'),(arm,cap,0)):
                    if j:s[field].append(value)
                    else:s[field][i]=value
        print(x['id'],x['i'],a,envelope(s,slice(17)))
    if len(sys.argv)>3:
        data=[]
        keys=[]
        caps=[]
        for L in range(-4,37,4):
            for T in range(0,19,6):
                _,_,_,w=sample(L,T)
                row=[]
                for i,parts in zip(mapping,read()):
                    if i not in split:continue
                    total=0
                    for j,ids in enumerate(split[i]):
                        cap=sum(parts[k][0] for k in ids)
                        path=sum(parts[k][0]*parts[k][1] for k in ids)/cap
                        total+=path*cap
                        if not data:
                            keys.append([int(i),j])
                            caps.append(cap)
                        row.extend(np.round(path.flatten()*1e7).astype(int).tolist())
                    assert np.allclose(total,w[i]*c[i])
                data.append(row)
        sparse=[[j,*v] for j,v in enumerate(np.array(data).T.tolist()) if any(v)]
        json.dump(dict(keys=keys,caps=caps,sparse=sparse),open(sys.argv[3],'w'),separators=(',',':'))
