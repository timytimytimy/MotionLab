// Run from model-training with the pinned MS-Human-700 checkout as argv[2].
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';

function audit([mapping,paths,...files]) {
  const main=files.pop();
  if (!/<body name="pelvis"[^>]*>(?:(?!<\/?body\b)[\s\S])*<include file="Body_Primary\/Body_Torso_Simple\.xml"/.test(main)) throw Error('parent');
  const aliases = {
    OP:['OPP'], RI2:['1stDI_MC1','1stDI_MC2'], UI_UB2:['1stPI'],
    RI3:['2ndDI'], UI_UB3:['3rdDI'], RI4:['2ndPI'], UI_UB4:['4thDI'],
    RI5:['3rdPI'], UI_UB5:['ADM'], LU_RB2:['LUMI'], LU_RB3:['LUMM'],
    LU_RB4:['LUMR'], LU_RB5:['LUML']
  };
  function unique(map,k,v) {
    if (!k || map.has(k)) throw Error('missing or duplicate '+k);
    map.set(k,v);
  }
  function attr(tag,key) {
    const s = tag.match(new RegExp('\\s'+key+'="([^"]*)"'));
    if (!s) throw Error(tag);
    return s[1];
  }
  // Narrow reader for the pinned XML fragments. No external includes.
  function read(body,tendon,muscle,parent='include_parent') {
    const stack=[parent], sites=new Map(), routes=new Map(), acts=new Map();
    const clean = s=>s.replace(/<!--[\s\S]*?-->/g,'');
    for (const [x] of clean(body).matchAll(/<\/?(?:body|site)\b[^>]*>/g)) {
      if (x.startsWith('</body')) stack.pop();
      else if (x.startsWith('<body')) stack.push(attr(x,'name'));
      else if (x.startsWith('<site')) unique(sites,attr(x,'name'),stack.at(-1));
    }
    if (stack.length!==1) throw Error('nesting');
    for (const [x] of clean(tendon).matchAll(/<spatial\b[^>]*>[\s\S]*?<\/spatial>/g)) {
      unique(routes,attr(x,'name'),[...x.matchAll(/<site\b[^>]*>/g)].map(([t])=>attr(t,'site')));
    }
    for (const [x] of clean(muscle).matchAll(/<general\b[^>]*>/g)) {
      unique(acts,attr(x,'name'),{key:attr(x,'tendon'),N:+attr(x,'gainprm').trim().split(/\s+/)[2]});
    }
    return name=>{
      const act=acts.get(name);
      if (!act || !(act.N>0)) throw Error(name);
      const points=routes.get(act.key).map(k=>sites.get(k));
      if (points.length<2 || points.some(p=>!p)) throw Error(name+' sites');
      return {points,N:act.N};
    };
  }
  const arm=read(...files.slice(0,3)), torso=read(...files.slice(3),'pelvis');
  const channels = new Map();
  for (const row of paths.trim().split(/\r?\n/).slice(1)) {
    const [n,h]=row.split(',');
    unique(channels,n,h);
  }
  const rows = ['channel,host_owners,proxy,proxy_owners,proxy_gain_N,match,donor_side,admission'];
  const names=new Set();
  for (const line of mapping.trim().split(/\r?\n/).slice(1)) {
    const fields=line.split(',');
    if (fields.at(-1)!=='no_local') continue;
    const n=fields[0], left=n.endsWith('_left'), key=n.replace(/_left$/,'');
    const hand=Object.hasOwn(aliases,key);
    const candidates=hand?aliases[key]:[n.replaceAll('.','_')];
    const records=candidates.map(hand?arm:torso);
    const host=channels.get(n);
    if (!host || names.has(n)) throw Error(n);
    names.add(n);
    const norm=s=>hand?s.replace(/_[rl]$/,''):s;
    const proxy=records.map(r=>r.points.join('>'));
    const match=records.every(r=>r.points.map(norm).join('>')===host.split('>').map(norm).join('>'));
    rows.push([n,host,candidates.join('+'),proxy.join('|'),records.reduce((a,r)=>a+r.N,0).toFixed(6),
      match?'owner_sequence_only':'different',hand?(left?'contralateral':'right'):'same','blocked'].join(','));
  }
  if (channels.size!==416 || names.size!==72 || rows.length!==73) throw Error('inventory');
  return rows.join('\n')+'\n';
}

const dir=process.argv[2];
if (!dir) throw Error('expected MS-Human-700 root');
const inputs=[
  'handbook/cpu-v16/map.csv','handbook/cpu-v8/paths.csv',
  ...['Body_Manipulation/Body_Arm_Hand_r.xml','Tendon/Tendon_Arm_Hand_r.xml',
    'Muscle/Muscle_Arm_Hand_r.xml','Body_Primary/Body_Torso_Simple.xml',
    'Tendon/Tendon_Torso.xml','Muscle/Muscle_Torso.xml','MS-Human-700.xml'
  ].map(p=>join(dir,p))
].map(p=>readFileSync(p,'utf8'));
const csv=audit(inputs);
assert.equal(csv.split('\n').filter(row=>row.includes('owner_sequence_only')).length,16);
for (const [i,old,value] of [[0,'no_local','other'],[8,'<body name="pelvis"','<body name="hip"'],
    [3,'site="LUMI-P1"','site="absent"'],[4,'name="LUMI"','name="other"']]) {
  const damaged=inputs.slice();
  damaged[i]=damaged[i].replace(old,value);
  assert.throws(()=>audit(damaged));
}
process.stdout.write(csv);
