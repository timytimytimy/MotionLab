// Linearized volume constraint. Three active boundaries drive signed inward
// displacements. The pressure multiplier supplies the opposing surface forces.
export function cavity({wall,diaphragm,floor,shortening=0}){
 const a=[wall,diaphragm,floor]
 if(!a.every(v=>Number.isFinite(v)&&v>=0&&v<=1)||!Number.isFinite(shortening))throw RangeError('activation')
 const end=Math.PI*.1**2,areas=[2*Math.PI*.1*.3303,end,end]
 const k=[1.6e6,90000,120000],max=[4800,710,635]
 const active=a.map((v,i)=>v*max[i])
 const compliance=areas.reduce((s,A,i)=>s+A*A/k[i],0)
 const displaced=active.reduce((s,F,i)=>s+areas[i]*F/k[i],end*shortening)
 const pa=Math.max(0,displaced/compliance)
 const displacement=active.map((F,i)=>(F-pa*areas[i])/k[i])
 const residual=displacement.reduce((s,x,i)=>s+areas[i]*x,end*shortening)
 return {pressurePa:pa,pressure:pa/1000,active,displacement,residual,stiffness:end**2/compliance,slack:pa===0}
}

// Equal-pressure, zero-excursion target. Limit all three drives together
// to preserve the volume constraint. Actual pressure always drives torque.
export function pressureTarget(kPa,limits=[1,1,1]){
 if(!Number.isFinite(kPa)||kPa<0||limits.length!==3||!limits.every(v=>Number.isFinite(v)&&v>=0&&v<=1))
  throw RangeError('腹压或能力范围无效')
 const end=kPa*10*Math.PI,required=[end*6.606/4800,end/710,end/635]
 const scale=kPa===0?1:Math.min(1,...required.map((v,i)=>limits[i]/v))
 const [wall,diaphragm,floor]=required.map(v=>Math.min(1,v*scale))
 const air=cavity({wall,diaphragm,floor})
 return {...air,wall,diaphragm,floor,targetPa:kPa*1000,limited:scale<1}
}

// One generalized spine equation in the adapter's signed units. The
// extensor groups share a drive. Fixed groups contribute before the solve.
export function spineBalance({offset,coefficients,capacity,drives,limit=1}){
 let free=offset,gain=0
 if(coefficients.length!==capacity.length||drives.length!==capacity.length)throw RangeError('脊柱维度不一致')
 for(let i=0;i<capacity.length;i++){
  if(drives[i]===null)gain+=coefficients[i]
  else free+=coefficients[i]*drives[i]
 }
 const drive=-free/gain
 if(!Number.isFinite(drive)||drive<0||drive>limit)return {error:'capacity',drive,free,gain}
 return {drive,free,gain,residual:free+gain*drive,active:capacity.map((c,i)=>c*(drives[i]??drive))}
}
