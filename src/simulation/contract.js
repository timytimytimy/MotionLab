import {personalBody} from '../human/personal.js'
import {physics} from '../biomechanics/human/physical.js'
import {taskFor} from '../tasks/lifts.js'

export const schema='motionlab.trial/2'
const freeze=x=>{
 if(x&&typeof x==='object'&&!Object.isFrozen(x)){
  Object.values(x).forEach(freeze)
  Object.freeze(x)
 }
 return x
}
const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==='object'?
 Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x
// Reproducibility tag only. Never used to authorize input or restore state.
export function tag(data){
 const s=JSON.stringify(canonical(data))
 let v=2166136261
 for(let i=0;i<s.length;i++)v=Math.imul(v^s.charCodeAt(i),16777619)
 return (v>>>0).toString(16).padStart(8,'0')
}
export function compileHuman(profile){
 return freeze(personalBody(profile))
}
export function descriptor(motion){
 const task=motion.task??taskFor(motion.id)
 if(!task.kind)throw Error('缺少任务声明')
 const hinge=task.kind==='hinge'
 const allowed=hinge?['wrist-load']:['palm-shaft','sole-ground',
  ...(task.supine?['pelvis-pad','thorax-pad','head-pad']:[]),
  ...(task.backContact?['thorax-shaft']:[]),...(task.plateSupport?['plates-ground']:[])]
 return freeze({revision:2,kind:task.kind,allowed,
  scope:hinge?'left-forearm-hand':'body-bar',
  goal:'track-prescribed-pose',success:'contacts-and-capacity',initial:'first-sample',
  floorY:task.supine?physics.padY-physics.padHeight:0})
}
export function manifest(motion,body){
 return freeze({task:descriptor(motion),mode:'inverse',model:physics.revision,
  body:tag(body.personal),environment:physics,units:'SI',coordinates:'world.Y-up.xyzw',
  controller:'prescribed/1',solver:'NE-Clarabel/4',preprocess:'quadratic/1',
  capability:{contact:'geometry-proxies',capacity:'fixed',reaction:'estimated',prediction:false},
  sources:{mass:'profile',inertia:'prior',strength:'prior',pressure:'assumed',contact:'inferred',pose:'input'}})
}
export function controls(raw={}){
 if(!raw||typeof raw!=='object'||Array.isArray(raw)||Object.keys(raw).some(k=>!['capacityMode','weighting','kneeMVC','ankleMVC','hipMVC','pressurePa','effort','region','limb','limit','backLimit'].includes(k)))
  throw Error('不支持的干预')
 const {pressurePa=physics.pressurePa,effort,region,limb='both',limit=100,backLimit=100}=raw
 const {capacityMode='v70',weighting='volume',hipMVC=0,kneeMVC=0,ankleMVC=0}=raw
 if(!['size','v70'].includes(capacityMode)||!['activation','volume'].includes(weighting)||
  ![hipMVC,kneeMVC,ankleMVC].every(x=>Number.isFinite(x)&&x>=0&&x<=2500))throw Error('力量标定或募集准则无效')
 const valid=x=>Number.isFinite(x)&&x>=0&&x<=100
 if(!Number.isFinite(pressurePa)||pressurePa<0||pressurePa>20000||!valid(limit)||!valid(backLimit)||
    !['l','r','both'].includes(limb))throw Error('干预参数无效')
 if(effort){
  if((effort.left??50)!==50||effort.spread)throw Error('左右分担和水平预载无法由轨迹确定，请用中性条件或提供独立载荷')
  if(!valid(effort.capacity)||!['both','l','r'].includes(effort.side)||
    (effort.capacity<100&&!['major','front','long'].includes(effort.muscle)))throw Error('该肌群暂无独立动态力臂或限制无效')
 }
 return {capacityMode,weighting,hipMVC,kneeMVC,ankleMVC,pressurePa,limit,limb,backLimit,...(region?{region}:{}),...(effort?{effort:{side:effort.side,capacity:effort.capacity,muscle:effort.muscle}}:{})}
}
export function compileTrial(motion,trial){
 const body=compileHuman(trial.profile),spec=manifest(motion,body),legacy=trial.schema==='motionlab.trial/1'
 // Accept exact V69 and V70 manifests as inputs, never as a
 // saved solution. Recompute the run tag and every output.
 const migrated=!legacy&&['studio-si/2','studio-si/3'].includes(trial.spec?.model)
 let expected=spec
 if(migrated&&trial.spec.model==='studio-si/3'){
  expected={...spec,model:'studio-si/3',solver:'NE-Clarabel/3',environment:{...physics,revision:'studio-si/3'}}
 }else if(migrated){
  const {handWidth,...old}=physics
  expected={...spec,model:'studio-si/2',solver:'NE-Clarabel/2',environment:{...old,revision:'studio-si/2'}}
 }
 if(!legacy&&JSON.stringify(canonical(expected))!==JSON.stringify(canonical(trial.spec)))throw Error('人体、物理版本或接触声明不匹配')
 if(!legacy&&!trial.controls)throw Error('缺少干预声明')
 const c=controls(legacy?{}:migrated?{...trial.controls,capacityMode:'v70'}:trial.controls)
 if(spec.task.scope!=='body-bar'&&(c.hipMVC||c.kneeMVC||c.ankleMVC||c.effort||c.limit<100||c.backLimit<100))throw Error('所选限制超出局部模型范围')
 const task=spec.task,has=k=>task.allowed.includes(k)
 const run=tag([legacy,spec,c,trial.loadKg,trial.gripM,trial.toeRad,trial.frames])
 return {body,legacy,migrated,run,spec,task:{...task,supine:has('thorax-pad'),headPad:has('head-pad'),
  plateSupport:has('plates-ground'),backContact:has('thorax-shaft')},
  policy:{...c,pressure:c.pressurePa/1000,power:body.personal.profile.power,unified:true,activationDynamics:true}}
}
