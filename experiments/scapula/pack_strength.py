"""Pack validated, strength-specific solutions. Usage: pack_strength.py <folder> <output>."""
from pathlib import Path
import sys, struct, math, json, base64

def pack(folder, output):
    entries={}
    paths=sorted(folder.glob('*.json'))
    curves=0
    for path in paths:
        for axis,v,s,kg,level,t,r,lower,need,solutions in json.loads(path.read_text()):
            args=dict(grip=76,flare=75,palm=19,touch=9,stop=0)
            if axis.startswith('pair'):
                args.update(grip=int(axis[4:]),flare=v)
            elif axis!='core':
                args[axis]=v
            key=bytes([*args.values(),s+5,kg,level,round(t*100),round(r*2+20)])
            assert key not in entries and 0<=need<1000 and 0<=lower<=60
            row=bytearray(struct.pack('<ffB',need,lower,len(solutions)))
            previous=6
            for scale,peak,elbow,*forces in solutions:
                assert need<=scale<previous and peak<=scale+1e-7 and math.isfinite(elbow)
                assert len(forces)==33 and all(math.isfinite(v) and v>=0 for v in forces)
                previous=scale
                # Sparse active bundles. Remove numerical noise below 0.00001 N.
                bits=sum(1<<i for i,x in enumerate(forces) if x>=1e-5)
                row.extend(struct.pack('<Bff',round(scale*4),peak,elbow))
                row.extend(bits.to_bytes(5,'little'))
                for x in forces:
                    if x>=1e-5:row.extend(struct.pack('<f',x))
                curves+=1
            for factor in ([1,1.5]+[i/4 for i in range(8,21)] if kg==100 else [1,1.5,2,2.5,3]):
                applicable=[x for x in solutions if x[0]>=factor]
                assert (not applicable and need>factor) or (need>factor or applicable[-1][1]<=factor+1e-7)
            entries[key]=row
    raw=b''.join(k+entries[k] for k in sorted(entries))
    print(len(paths),'files',len(entries),'frames',curves,'solutions',len(raw),'bytes')
    output.write_text(json.dumps(dict(count=len(entries),scaleUnits=4,data=base64.b64encode(raw).decode()),separators=(',',':'))+'\n')

if __name__=='__main__':pack(*map(Path,sys.argv[1:]))
