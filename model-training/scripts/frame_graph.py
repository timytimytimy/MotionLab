"""Trace site and wrap owners to the root. Keep auxiliary frames visible."""
from pathlib import Path
import csv,sys,json,xml.etree.ElementTree as ET
from mechanics import build
from paired_mechanics import FILES,digest

def source(path,sha):
    if digest(path)!=sha:raise ValueError(path)
    root=ET.parse(path)
    parent={v:u for u in root.iter() for v in u}
    edges={}
    for j in root.iter():
        if not j.tag.endswith('Joint') or j.get('name') in (None,'default'):continue
        if j.findtext('parent_body'):
            p=j.findtext('parent_body')
            b=parent[parent[j]].get('name')
        else:
            frames={v.get('name'):v.findtext('socket_parent').split('/')[-1] for v in j.iter('PhysicalOffsetFrame')}
            def bone(which):
                k=j.findtext('socket_'+which+'_frame').split('/')[-1]
                return frames.get(k,k)
            p=bone('parent')
            b=bone('child')
        if b in edges or not b:raise ValueError(b)
        edges[b]=(p,j.get('name'))
    return edges

def trace(edges,b):
    nodes=[]
    while b not in ('ground','world'):
        if b in nodes:raise ValueError('cycle')
        nodes.append(b)
        b=edges[b][0]
    return nodes+[b]

def graph(folder,rows):
    m=build(False)
    host={m.body(i).name:(m.body(m.body_parentid[i]).name,'+'.join(m.joint(j).name for j in range(m.njnt) if m.jnt_bodyid[j]==i) or 'fixed') for i in range(1,m.nbody)}
    graphs={'host':host,**{k:source(folder/f,h) for k,(f,h) in FILES.items()}}
    reached={}
    for x in rows:
        sources=[('host',set([p[1] for p in x['points']]+[w[2] for w in x['wraps']]))]
        if x['ref']:sources.append((x['ref']['group'],set(p[1] for p in x['ref']['points'])))
        for k,bones in sources:
            for b in bones:
                for v in trace(graphs[k],b)[:-1]:reached.setdefault((k,v),set()).add(x['name'])
    for (k,v),channels in sorted(reached.items()):
        yield [k,v,*graphs[k][v],len(channels),'>'.join(trace(graphs[k],v))]
if __name__=='__main__':
    with open(sys.argv[2]) as src:
        writer=csv.writer(sys.stdout,lineterminator='\n')
        writer.writerow(['model','child','parent','joint','channels_in_subtree','ancestry'])
        writer.writerows(graph(Path(sys.argv[1]),map(json.loads,src)))
