import {checkTests,fitTests} from '../biomechanics/human/angle-tests.js'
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
// Never transfer functions or trust a declaration embedded in an uploaded trajectory.
export function workerMotion(motion){
 const {kind,supine,backContact,plateSupport}=motion.task??taskFor(motion.id)
 return {motionId:motion.id,task:{kind,supine,backContact,plateSupport}}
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
  controller:'prescribed/1',solver:'NE-Clarabel/14',preprocess:'quadratic/1',
  capability:{contact:'geometry-proxies',capacity:'fixed',reaction:'estimated',prediction:false},
  sources:{mass:'profile',inertia:'prior',strength:'prior',pressure:'assumed',contact:'inferred',pose:'input'}})
}
export const regionalKeys=['backMVC','elbowMVC','tricepsMVC','wristMVC','shoulderMVC']
export function controls(raw={}){
 if(!raw||typeof raw!=='object'||Array.isArray(raw)||Object.keys(raw).some(k=>![...regionalKeys,'drive','breathing','tests','capacityMode','weighting','kneeMVC','ankleMVC','hipMVC','pressurePa','effort','region','limb','limit','backLimit'].includes(k)))
  throw Error('不支持的干预')
 const {drive,breathing}=raw
 if(drive!==undefined&&(!drive||!['hip','knee','ankle','elbow','shoulderX','L5/S1'].includes(drive.axis)||
   !Number.isFinite(drive.minimum)||drive.minimum<0||drive.minimum>1))throw RangeError('共收缩设置无效')
 if(breathing!==undefined&&(!Array.isArray(breathing)||breathing.length!==3||
   !breathing.every(v=>Number.isFinite(v)&&v>=0&&v<=1)))throw RangeError('腹腔边界能力无效')
 const {pressurePa=physics.pressurePa,effort,region,limb='both',limit=100,backLimit=100}=raw
 const {capacityMode='size',weighting='volume',hipMVC=0,kneeMVC=0,ankleMVC=0}=raw
 if(!['size','reference'].includes(capacityMode)||!['activation','volume'].includes(weighting)||
  ![hipMVC,kneeMVC,ankleMVC,...regionalKeys.map(k=>raw[k]??0)].every(x=>Number.isFinite(x)&&x>=0&&x<=2500))throw Error('力量标定或募集准则无效')
 const valid=x=>Number.isFinite(x)&&x>=0&&x<=100
 if(!Number.isFinite(pressurePa)||pressurePa<0||pressurePa>20000||!valid(limit)||!valid(backLimit)||
    !['l','r','both'].includes(limb))throw Error('干预参数无效')
 if(effort){
  if((effort.left??50)!==50||effort.spread)throw Error('左右分担和水平预载无法由轨迹确定，请用中性条件或提供独立载荷')
  if(!valid(effort.capacity)||!['both','l','r'].includes(effort.side)||
    (effort.capacity<100&&!['major','front','long'].includes(effort.muscle)))throw Error('该肌群暂无独立动态力臂或限制无效')
 }
 return {...(drive?{drive:{axis:drive.axis,minimum:drive.minimum}}:{}),...(breathing?{breathing:breathing.slice()}:{}),...(raw.tests===undefined?{}:{tests:checkTests(raw.tests,raw)}),...Object.fromEntries(regionalKeys.map(k=>[k,raw[k]??0])),capacityMode,weighting,hipMVC,kneeMVC,ankleMVC,pressurePa,limit,limb,backLimit,...(region?{region}:{}),...(effort?{effort:{side:effort.side,capacity:effort.capacity,muscle:effort.muscle}}:{})}
}
export function compileTrial(motion,trial,{fit=true}={}){
 const body=compileHuman(trial.profile),spec=manifest(motion,body),legacy=trial.schema==='motionlab.trial/1'
 // The former environment field is checked only when importing historical input.
 const oldVersion=Number(trial.spec?.model?.match(/^studio-si\/([2-9]|10|11|12|13)$/)?.[1])
 const migrated=!legacy&&!!oldVersion
 let expected=spec
 if(migrated){
  const revision=trial.spec.model
  const environment={...physics,revision}
  if(oldVersion===2)delete environment.handWidth
  if('pathScale' in trial.spec.environment){
   if(oldVersion>=5||trial.spec.environment.pathScale!==2.5)throw Error('旧版人体参数不匹配')
   environment.pathScale=trial.spec.environment.pathScale
  }
  expected={...spec,model:revision,solver:'NE-Clarabel/'+oldVersion,environment}
 }
 if(!legacy&&JSON.stringify(canonical(expected))!==JSON.stringify(canonical(trial.spec)))throw Error('人体、物理版本或接触声明不匹配')
 if(!legacy&&!trial.controls)throw Error('缺少干预声明')
 const c=controls(legacy?{}:migrated&&oldVersion<5?{...trial.controls,capacityMode:'size'}:trial.controls)
 if(spec.task.scope!=='body-bar'&&(c.breathing||(c.drive&&c.drive.axis!=='elbow')||c.tests||c.backMVC||c.wristMVC||c.shoulderMVC||c.hipMVC||c.kneeMVC||c.ankleMVC||c.effort||c.limit<100||c.backLimit<100))throw Error('所选限制超出局部模型范围')
 const task=spec.task,has=k=>task.allowed.includes(k)
 const {values,reports}=fit?fitTests(body.personal,c):{values:{},reports:{}}
 const run=tag([legacy,spec,c,trial.loadKg,trial.gripM,trial.toeRad,trial.frames])
 return {body,legacy,migrated,run,spec,task:{...task,supine:has('thorax-pad'),headPad:has('head-pad'),
  plateSupport:has('plates-ground'),backContact:has('thorax-shaft')},
  reports,policy:{...c,...values,pressure:c.pressurePa/1000,power:body.personal.profile.power,unified:true,activationDynamics:true}}
}
