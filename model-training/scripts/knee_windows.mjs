// Reconstruct disjoint windows from arithmetic means in knee_transfer.Trial.report.
export function summarize(files) {
  const out=[]
  const check=(v,k)=>{if(!v)throw Error(k)}
  for(const ms of [1,0.5,0.25])for(const mode of ['fixed','inverse','shear','midpoint','reserve']){
    const [head,...lines]=files['loaded_'+mode+'_'+ms+'.csv'].trim().split(/\r?\n/)
    const keys=head.split(',')
    check(lines.length===6 && keys.length===new Set(keys).size,'shape')
    const data={}
    for(const line of lines){
      const cols=line.split(',')
      check(cols.length===keys.length && cols.every(x=>x.trim()),'columns')
      const row=Object.fromEntries(keys.map((k,i)=>[k,['side','mode'].includes(k)?cols[i]:Number(cols[i])]))
      const id=row.side+row.from_ms
      check(!data[id] && row.mode===mode && row.ms===ms && ['r','l'].includes(row.side),'layout')
      check([0,10,90].includes(row.from_ms) && row.to_ms===(row.from_ms===0?10:100),'window')
      check(Object.values(row).every(v=>typeof v==='string'||Number.isFinite(v)),'finite')
      check(row.min_z>0 && row.actual_z>=row.min_z && row.initial_contacts===row.inverse_contacts,'support')
      check(Math.abs(Math.hypot(row.actual_x-row.target_x,row.actual_y-row.target_y)-row.shear_error)<1e-5,'shear')
      data[id]=row
    }
    const a=data.r0,b=data.l0
    const weight=a.target_z+b.target_z
    check(weight>0 && Math.abs(a.target_y+b.target_y)<1e-4,'target')
    for(const row of Object.values(data))for(const k of ['target_x','target_y','target_z','z_end_mm','dz_mm','roll_deg','pitch_deg'])
      check(row[k]===data[row.side+'0'][k],'changing target or reset')
    let impulse=0
    for(const [start,end] of [[0,10],[10,90],[90,100]]){
      const at=(side,axis)=>{
        const get=t=>data[side+t]['actual_'+axis]
        return start===10?(9*get(10)-get(90))/8:get(start)
      }
      const y=at('r','y'),l=at('l','y'),z=at('r','z')+at('l','z')
      const delta=z-weight
      impulse+=delta*(end-start)/1000
      out.push({ms,mode,start,end,weight_N:weight,total_N:z,vertical_error_pct:100*delta/weight,
        net_y_N:y+l,opposed_y_N:(y-l)/2,target_opposed_N:(a.target_y-b.target_y)/2,
        net_x_N:at('r','x')+at('l','x'),cumulative_error_Ns:impulse,pelvis_at_100_mm:a.z_end_mm})
    }
    const direct=.01*(a.actual_z+b.actual_z)+.09*(data.r10.actual_z+data.l10.actual_z)-.1*weight
    check(Math.abs(direct-impulse)<1e-10,'impulse closure')
  }
  return out
}

export function table(rows){
  const cols=Object.keys(rows[0])
  return [cols.join(','),...rows.map(r=>cols.map(c=>typeof r[c]==='number'? Number(r[c].toFixed(8)):r[c]).join(','))].join('\n')+'\n'
}
export function chart(rows){
  const a=['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="510" viewBox="0 0 930 510"><rect width="930" height="510" fill="#121e30"/><g font-family="DejaVu Sans,sans-serif" fill="#eff5ff">']
  const label=(x,y,t,size=15,c='#eff5ff')=>a.push(`<text x="${x}" y="${y}" font-size="${size}" fill="${c}">${t}</text>`)
  label(25,39,'Knee fixture   /   ground reaction over 100 ms',24)
  label(25,69,'0.25 ms integration  ·  bilateral support relative to static target  ·  no policy',16,'#c2d4eb')
  for(const [x,title] of [[25,'Condition'],[162,'0–10 ms'],[326,'10–90 ms'],[490,'90–100 ms'],[665,'Impulse'],[795,'Pelvis Δz']])label(x,116,title,16)
  for(const [i,mode] of ['fixed','inverse','shear','midpoint','reserve'].entries()){
    const y=159+i*57
    label(25,y,mode,17)
    const trial=rows.filter(r=>r.ms===0.25&&r.mode===mode)
    for(const [j,r] of trial.entries()){
      const x=150+j*164
      const deficit=-r.vertical_error_pct
      a.push(`<rect x="${x}" y="${y-25}" width="145" height="38" rx="4" fill="#ed865c" opacity="${Math.min(1,.08+Math.abs(deficit)/35)}"/>`)
      label(x+30,y,r.vertical_error_pct.toFixed(2)+'%',17)
    }
    label(665,y,trial[2].cumulative_error_Ns.toFixed(2)+' Ns')
    label(795,y,trial[2].pelvis_at_100_mm.toFixed(2)+' mm')
  }
  const last=rows.find(r=>r.ms===0.25&&r.mode==='shear'&&r.start===90)
  label(25,450,`Shear, final window   /   target (R − L)/2 = ${last.target_opposed_N.toFixed(2)} N, measured ${last.opposed_y_N.toFixed(2)} N, net ${last.net_y_N.toFixed(2)} N.`,16,'#ffb79b')
  label(25,484,'Three disjoint averages. Impulse is the integrated vertical force error over 0–100 ms.',15,'#c2d4eb')
  return a.join('')+'</g></svg>\n'
}
export function tests(files){
  const name='loaded_fixed_1.csv'
  const original=files[name].trim().split(/\r?\n/)
  for(const [key,value] of [['from_ms','10'],['to_ms','90'],['actual_y','100'],['ms','0.5'],['target_z','NaN'],['min_z','0']]){
    const lines=original.slice(),row=lines[1].split(','),col=lines[0].split(',').indexOf(key)
    if(col<0 || row[col]===value)throw Error('bad test')
    row[col]=value
    lines[1]=row.join(',')
    let caught=false
    try{summarize({...files,[name]:lines.join('\n')})}catch{caught=true}
    if(!caught)throw Error('missed '+key)
  }
  const fixture={}
  for(const [file,source] of Object.entries(files)){
    const [header,...lines]=source.trim().split(/\r?\n/)
    const keys=header.split(',')
    fixture[file]=[header,...lines.map(line=>{
      const row=line.split(',')
      const start=+row[keys.indexOf('from_ms')]
      row[keys.indexOf('actual_z')]=String(start===0?400:start===10?410:490)
      row[keys.indexOf('min_z')]='1'
      return row.join(',')
    })].join('\n')
  }
  for(const r of summarize(fixture))
    if(r.total_N!==({0:800,10:800,90:980})[r.start])throw Error('weighted means')
}

import {readFileSync,writeFileSync,mkdirSync} from "node:fs"
import {join} from "node:path"
const files={}
for(const ms of [1,0.5,0.25])for(const mode of ['fixed','inverse','shear','midpoint','reserve']){
  const name='loaded_'+mode+'_'+ms+'.csv'
  files[name]=readFileSync(new URL('../handbook/cpu-v67/'+name,import.meta.url),'utf8')
}
tests(files)
const rows=summarize(files)
const dir=process.argv[2]||'out115'
mkdirSync(dir,{recursive:true})
writeFileSync(join(dir,'windows.csv'),table(rows))
writeFileSync(join(dir,'windows.svg'),chart(rows))
