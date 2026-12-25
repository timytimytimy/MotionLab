// Dependency-free audit of the published aggregate evidence. No model or training access.
export function audit(files) {
  function require(ok, label) { if (!ok) throw Error(label) }
  function parse(path) {
    const [header,...lines] = files[path].trim().split(/\r?\n/)
    const keys = header.split(',')
    require(new Set(keys).size === keys.length, 'duplicate header')
    return lines.map(line => {
      const row = line.split(',')
      require(row.length === keys.length && !line.includes('"'), 'unexpected csv')
      return Object.fromEntries(keys.map((k,i)=>[k,row[i]]))
    })
  }
  function num(v) {
    require(typeof v === 'string' && v.trim() !== '' && Number.isFinite(+v),'bad number')
    return Number(v)
  }
  function one(rows,filter) {
    const subset=rows.filter(r=>Object.entries(filter).every(([k,v])=>num(r[k])===v))
    require(subset.length===1,JSON.stringify(filter))
    return subset[0]
  }
  const limits=parse('cpu-v109/capacity.csv')
  const cones=parse('cpu-v108/cone.csv')
  const finite=cones.filter(x=>x.mu!=='unbounded')
  const widths=parse('cpu-v111/width.csv')
  require(cones.length===84 && finite.length===63,"cone count")
  const keys=new Set()
  for (const r of [...cones,...widths]) {
    const key=[r.width??'base',r.deg,r.level,r.kg??'20',r.mu].join('/')
    require(!keys.has(key),'duplicate trial')
    keys.add(key)
    require(num(r.check)>=0 && num(r.check)<=1e-5 && num(r.residual_Nm)>=0,'closure')
    for (const side of ['right','left']) {
      const normal=num(r[side+'_N']), tangent=num(r[side+'_tangent_N'])
      require(normal>=-1e-5 && tangent>=0,'unilateral')
      if (r.mu!=='unbounded') require(tangent<=num(r.mu)*normal+1.1e-5,'friction')
    }
  }
  const coverage=[]
  let pairs=0, compared=0, maxGap=0, maxRepeat=0
  for (const width of [610,700,780,810,900]) {
    const rows=parse('cpu-v111/audit_'+width+'.csv')
    require(rows.length===16,'side count')
    let accepted=0
    for (const deg of [0,30,60,90]) for (const level of [2,4]) {
      const sides=['r','l'].map(side=>one(rows.filter(r=>r.side===side),{chart_deg:deg,level}))
      const good=sides.map(r=>{
        const err=num(r.err_mm), excess=num(r.over_deg)
        require(err>=0 && excess>=0 && ['0','1'].includes(r.solver),'invalid metric')
        const valid=r.solver==='1' && err<0.001 && Math.abs(num(r.blade_gap_mm))<0.001 &&
          num(r.hull_gap_mm)>=0 && excess<1e-6
        require(num(r.admit)===Number(valid),'admission')
        return valid
      })
      if (!good.every(Boolean)) continue
      pairs++
      accepted++
      for (const mu of [0.5,1]) {
        const key={deg,level,mu}
        const w=one(widths,{width,...key})
        require(num(w.check)<=1e-5 && num(w.residual_Nm)>1e-5,'review load result')
        if (width!==780) continue
        let last=null, wasEmpty=false
        for (const n of [16,64,256]) {
          const r=one(limits,{...key,n})
          const empty=num(r.outer_empty)
          require([0,1].includes(empty),'empty flag')
          if (empty) {
            wasEmpty=true
            require(['min_inner','min_outer','max_inner','max_outer'].every(k=>r[k]===''),'empty bounds')
          } else {
            require(!wasEmpty,"empty outer cannot expand")
            // Inscribed vertices rotate with n. Only outer half-space sets are nested.
            const b=['min_outer','min_inner','max_inner','max_outer'].map(k=>num(r[k]))
            require(b[0]>=0 && b.every((v,i)=>!i || v>=b[i-1]-1e-6),'interval')
            if (last) require(b[3]<=last[3]+1e-6 && b[0]>=last[0]-1e-6,'nested outer polygons')
            last=b
            if (n===256) maxGap=Math.max(maxGap,b[3]-b[2])
          }
          if (n!==256) continue
          for (const kg of [0,5,20]) {
            const c=one(finite,{...key,kg})
            const residual=num(c.residual_Nm)
            require(num(c.check)<=1e-5 && residual>=0,'cone')
            const inside=!empty && kg>=last[1] && kg<=last[2]
            const outside=empty || kg<last[0] || kg>last[3]
            require(inside || outside,'ambiguous bracket')
            require(inside ? residual<=1e-5 : residual>1e-5,'solver disagreement')
            if (kg===20) maxRepeat=Math.max(maxRepeat,Math.abs(residual-num(w.residual_Nm)))
            compared++
          }
        }
      }
    }
    coverage.push({width,accepted})
  }
  require(pairs*2===widths.length && compared===limits.length && compared===42,'missing rows')
  require(maxRepeat<1e-5 && maxGap<0.001,'review precision')
  return {coverage,pairs,compared,maxGap,maxRepeat}
}
export function negative(audit,data) {
  const cases=[
    ['cpu-v111/audit_780.csv','admit','0'],
    ['cpu-v111/width.csv','residual_Nm','0'],
    ['cpu-v109/capacity.csv','max_outer','9'],
    ['cpu-v108/cone.csv','check','2'],
    ['cpu-v108/cone.csv','left_N','-20'],
    ['cpu-v108/cone.csv','right_tangent_N','8000']
  ]
  for (const [file,field,value] of cases) {
    const lines=data[file].split('\n')
    const row=lines[1].split(',')
    const col=lines[0].split(',').indexOf(field)
    if(col<0 || row[col]===value) throw Error('mutation missed')
    row[col]=value
    lines[1]=row.join(',')
    let caught=false
    try { audit({...data,[file]:lines.join('\n')}) } catch { caught=true }
    if (!caught) throw Error('not detected '+field)
  }
  return cases.length
}

import {readFileSync} from "node:fs"
const paths=['cpu-v109/capacity.csv','cpu-v108/cone.csv','cpu-v111/width.csv',
  ...[610,700,780,810,900].map(w=>'cpu-v111/audit_'+w+'.csv')]
const inputs=Object.fromEntries(paths.map(p=>[p,readFileSync(new URL('../handbook/'+p,import.meta.url),'utf8')]))
console.log(JSON.stringify({...audit(inputs), rejected:negative(audit, inputs)},null,2))
