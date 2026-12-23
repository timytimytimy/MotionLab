"""Extend the original 33-bundle atlas without replacing any original forces."""
from pathlib import Path
import sys, struct, math, json, base64
source,folder,out=map(Path,sys.argv[1:])
old=json.loads(source.read_text())
assert old.get('stride',142)==142
raw=base64.b64decode(old['data'])
original={raw[i:i+10]:raw[i+10:i+142] for i in range(0,len(raw),142)}
rows={}
for path in sorted(folder.glob('*.json')):
    for axis,v,s,kg,level,t,r,lower,elbow,*forces in json.loads(path.read_text()):
        args=dict(grip=76,flare=75,palm=19,touch=9,stop=0)
        if axis.startswith('pair'):
            args.update(grip=int(axis[4:]),flare=v)
        elif axis!='core':args[axis]=v
        k=bytes([*args.values(),s+5,kg,level,round(t*100),round(r*2+20)])
        assert k not in rows and math.isfinite(elbow) and 0<=lower<=60
        assert len(forces)==33 and all(math.isfinite(v) and v>=0 for v in forces)
        if k in original:
            assert lower==0
            a=original[k]
            error=max(abs(x-y) for x,y in zip(struct.unpack('<33f',a),forces))
            if error>.05:raise ValueError((path,list(k),error))
        else:
            assert lower>0 and t>=.9
            a=struct.pack('<33f',*forces)
        rows[k]=a+struct.pack('<ff',lower,elbow)
missing=original.keys()-rows.keys()
print('Original',len(original),'missing',len(missing),'new total',len(rows))
if missing:raise ValueError([list(x) for x in sorted(missing)[:5]])
raw=b''.join(k+rows[k] for k in sorted(rows))
old.update(stride=150,count=len(rows),data=base64.b64encode(raw).decode('ascii'))
out.write_text(json.dumps(old,separators=(',',':'),ensure_ascii=False)+'\n')
