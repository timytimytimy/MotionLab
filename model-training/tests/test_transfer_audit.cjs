// Run with node model-training/tests/test_transfer_audit.cjs
'use strict'
const {audit,loadArchive,witness,paired,diagram}=require('../scripts/transfer_audit.cjs')
let count=0
function test(value, name) {
  if (!value) throw new Error(name)
  count++
}
function reject(fn, expected) {
  try { fn() } catch (e) {
    test(e.message===expected, expected+': '+e.message)
    return
  }
  throw new Error('unexpected acceptance: '+expected)
}
const base=loadArchive()
const results=audit(base)
const svg=diagram(base)
test(!svg.includes('NaN') && svg.includes('196.2') && svg.match(/<polyline/g).length===4,'plot')
const complete=results.impulse.find(x=>x.variant==='bilateral_palm')
const weighted=196.2+2*20*complete.height_mm*1000/(31.625*(31.625+0.125))
const trace=base.refine_steps.trim().split('\n').filter(x=>x.startsWith('bilateral_palm,')).slice(0,-1)
const mean=trace.reduce((total,x,i)=>total+(trace.length-i)*Number(x.split(',')[13]),0)*2/(trace.length*(trace.length+1))
test(Math.abs(mean-weighted)<1e-5,'weighted identity')
test(results.impulse.length===6 && results.bench.length===32,'archive')
test(results.impulse.filter(r=>r.evidence==='no_rack').length===2,'bench has no rack')
test(results.impulse.filter(r=>r.evidence==='transient_clearance').length===2,'release')
test(results.bench.every(x=>x.height_mm<0),'terminal drop')
function corrupt(table,k,value,number=1) {
  const rows=base[table].split('\n')
  const cols=rows[number].split(',')
  const i=rows[0].split(',').indexOf(k)
  if (i<0) throw new Error('unknown field')
  cols[i]=value
  rows[number]=cols.join(',')
  return {...base,[table]:rows.join('\n')}
}
for (const [table,k,v,error] of [
  ['contacts','normal_N','NaN','invalid normal_N'],
  ['contacts','tangent_N','120','contact feasibility'],
  ['refine_steps','ms','0.25','clock'],
  ['refine_steps','axes','wrist','terminal'],
  ['refine_steps','block_r','0','vertical displacement'],
  ['refine_steps','end_gap_mm','0.1','gap continuity'],
  ['refine_steps','left','1','force partition'],
  ['mcp','target_constraint_Nm','0','static torque'],
  ['moments','constraint_Nm','1','joint dynamics'],
  ['approach','last_height_delta_mm','1','impossible displacement'],
  ['rollouts','plan_kg','40','window']
]) reject(()=>audit(corrupt(table,k,v)),error)

const supported={l:2,r:3,before:-0.1,after:0.1,remote:0,start:0,force:216,weight:196.2}
const free={...supported,start:1,l:0,r:0,before:0.1,left:108,right:108,back:0}
test(witness([supported,free]).best===1,'loaded then clear')
test(witness([free,free]).best===0,'no prior load')
test(witness([supported,free,supported,free]).best===1,'consecutive time')
for (const change of [{l:0.5},{r:-1,l:1},{nl:1},{nr:1},{before:0},{after:-0.1},
  {right:0},{left:-1},{remote:0.2},{back:1},{other:1}]) {
  test(witness([supported,{...free,...change}]).best===0,'invalid transition')
}

// Synthetic stationary rod: tests the receipt only. No native simulation.
const rows=[], controls=[]
for (const variant of ['index0','index-10']) for (const omit_plan of ['0','1']) {
  for (const dt_ms of ['0.125','0.25']) {
    controls.push({variant,omit_plan,dt_ms,valid_ms:dt_ms,axes:'test',
      peak_human_N:'196.2',last_height_delta_mm:'0'})
    for (const rack of [0,1]) for (const i of [1,2]) {
      const side=rack ? 48.1 : 98.1, support=rack ? 50 : 0
      rows.push({variant,omit_plan,dt_ms,rack,ms:+dt_ms*i,axes:i===2?'test':'',kg:20,
        fit_Nm:0,error_Ns:0,left:side,right:side,back:0,human_on_bar:2*side,
        support_l_N:support,support_r_N:support,block_l:support,block_r:support,
        hand_l_N:side,hand_r_N:side,other_normal_N:0,remote_mm:0,
        before_mm:rack?0:'',after_mm:rack?0:'',vz_m_s:0,bar_mm:0})
    }
  }
}
function csv(xs) {
  return [Object.keys(xs[0]).join(','),...xs.map(x=>Object.values(x).join(','))].join('\n')
}
const trials=paired(csv(rows),controls)
test(trials.length===16 && trials.filter(z=>z.evidence==='no_clearance').length===8,'pairs')
reject(()=>paired(csv(rows.slice(2)),controls),'coverage')
for (const [i,change,error] of [
  [0,{support_l_N:1},'control rack'],
  [2,{support_l_N:0},'force without normal'],
  [2,{vz_m_s:0.2},'bar speed'],
  [2,{bar_mm:5},'bar displacement'],
  [2,{before_mm:'1'},'rack gap']
]) reject(()=>paired(csv(rows.map((x,j)=>j===i?{...x,...change}:x)),controls),error)
console.log(count+' transfer audit checks passed')
