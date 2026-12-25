"""Reproducible scope and line-level triage. No third-party parser required."""
import re, subprocess, json, collections, pathlib, sys
base=sys.argv[1] if len(sys.argv)>1 else '0e6c0eba21cdee56ed5a1ab17d3152b5fe7fe265'
def git(*a):
    return subprocess.check_output(['git',*a]).decode().splitlines()
paths=git('ls-tree','-r','--name-only',base,'--','src','packages','native','build.mjs','scripts','templates','vendor')
code={'.c','.cpp','.js','.mjs','.py','.sh'}
flags={
 'route':r'\b(?:bench|squat|deadlift|sumo|elbow-demo|gripLimit|supine|backContact|pressureCoupling|headPad)\b',
 'policy':r'\b(?:gain|fixedCapacity|matchLoad|canMatch|capacity|pressure|friction|prior|fatigue|drive|preload|weakness|penalty|activation|inertia|strain|stiffness)\b',
 'domain':r'\b(?:clamp|limited|extrapolated|range|fallback|adapted|partial|reserve|unmet|pending|invalid)\b|Math\.(?:max|min)\(',
 'numeric':r'(?<![\w.])(?:\d*\.\d+|\d+[eE][+-]?\d+|[2-9]\d*|1\d+)(?![\w.])'
}
patterns={k:re.compile(v) for k,v in flags.items()}
def group(p):
    for k in ['packages/engine','packages/optimizer-clarabel','packages/adapter-opensim','packages/backend-mujoco','src/human','src/core','src/render','src/presentation','src/simulation','src/kinematics','src/biomechanics','src/tasks','src/motions/bench','src/motions/squat','src/motions/deadlift','src/motions/sumo-deadlift','src/motions/elbow-demo','src/families/deadlift','src/families/lower-body','native','vendor','scripts','templates']:
        if p.startswith(k+'/'):return k
    return 'entry'
def ranges(ns):
    runs=[]
    for n in ns:
        if runs and runs[-1][1]+1==n:runs[-1][1]=n
        else:runs.append([n,n])
    return ','.join(str(a) if a==b else f'{a}-{b}' for a,b in runs)
stats=collections.defaultdict(collections.Counter)
manifest=[]
for p in paths:
    ext=pathlib.Path(p).suffix
    kind='external' if p.startswith('vendor/') else 'binary-js' if p.endswith('inverse-bytes.js') else 'code' if ext in code else 'data' if ext=='.json' else 'other'
    g=group(p)
    stats[g][kind]+=1
    row=[p,kind]
    if kind=='code':
        lines=git('show',base+':'+p)
        stats[g]['lines']+=len(lines)
        source=[(i,x) for i,x in enumerate(lines,1) if not x.strip().startswith(('//','#','/*','*'))]
        row.append(str(len(lines)))
        for key,pattern in patterns.items():
            hits=[i for i,x in source if pattern.search(x)]
            stats[g][key]+=len(hits)
            row.append(ranges(hits))
    manifest.append('\t'.join(v or '-' for v in row+['']*(7-len(row))))
out=pathlib.Path(__file__).parent
(out/'scope.tsv').write_text('path\tkind\tlines\t'+'\t'.join(patterns)+'\n'+'\n'.join(manifest)+'\n')
print(base,len(paths),sum(stats.values(),collections.Counter()))
for k,v in sorted(stats.items()):print(k,v['code'],v['data'],v['lines'],v['route'],v['numeric'])
