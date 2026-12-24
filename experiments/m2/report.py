"""Always report unaltered reference results separately from diagnostic comparisons."""
import numpy as np,json,sys,collections,itertools
errors=collections.defaultdict(list)
flip=collections.Counter()
def rows(path):
    return map(json.loads,open(path))
for actual,original,anterior,derivative in itertools.zip_longest(*map(rows,sys.argv[1:])):
    tag=lambda r: tuple(r[k] for k in ('id','key','name','i'))
    assert tag(actual)==tag(original)==tag(anterior)
    motion=actual['id']
    raw=original['native']
    errs=actual['values']
    errors['74 axes'].extend(abs(x) for path in errs.values() for x in path[1:])
    errors['40 lengths'].extend(abs(path[0]) for path in errs.values())
    for i,k in enumerate(['glmax1','recfem','vaslat']):
        j=-1 if i else 1
        ref=raw[k][j]
        err=errs[k][j]
        if i==0:alt=derivative
        elif ref>0:
            alt=anterior['native'][k][j]
            flip[k]+=1
            assert ref+err/1000<0
        else:alt=ref
        errors[motion+' V69 raw'].append(abs(1000*(original['v'][i][1]-ref)))
        errors[motion+' M2 raw'].append(abs(err))
        errors[motion+' M2 branch/FD'].append(abs(err+1000*(ref-alt)))
        errors[k+' branch/FD'].append(abs(err+1000*(ref-alt)))
for name,v in errors.items():
    print(name,len(v),np.round(np.percentile(v,[95,100]),5))
print('positive reference extensor arms',flip)
