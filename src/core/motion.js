import {validateDisplay} from './descriptors.js'
// API v1 is DOM-free. Package code is trusted at build time; user files are data only.
export const API = 1
export const validId = id => typeof id==='string' && /^[a-z][a-z0-9-]{0,47}$/.test(id)
export function defineMotion(m) {
  const check=(ok,what)=>{if(!ok)throw Error('无效动作包 '+m.id+' · '+what)}
  check(validId(m.id)&&m.id!=='index'&&m.apiVersion===API,'id 或接口版本')
  check(typeof m.name==='string'&&m.name.trim()&&typeof m.version==='string'&&m.version,'名称或方案版本')
  for(const key of ['makePreset','validate','createModel'])check(typeof m[key]==='function',key)
  check(Number.isFinite(m.duration)&&m.duration>0,'时长')
  check(Number.isFinite(m.start)&&m.start>=0&&m.start<=1,'起始进度')
  let last=0
  for(const {name,end,target} of m.phases){
    check(name&&Number.isFinite(end)&&end>last&&end<=1&&Number.isFinite(target)&&target>=last&&target<=end,'动作阶段')
    last=end
  }
  check(last===1,'阶段须覆盖 0–1')
  const keys=new Set()
  for(const f of m.fields){
    check(/^[a-z][a-zA-Z0-9_-]*$/.test(f.key)&&!keys.has(f.key)&&f.label&&f.group,'参数 '+f.key)
    if(f.options){
      check(f.scope==='global'&&Array.isArray(f.options)&&f.options.length>0&&
        f.options.every(o=>typeof o.value==='string'&&o.value&&o.label)&&
        new Set(f.options.map(o=>o.value)).size===f.options.length,'选项 '+f.key)
    }else check(Number.isFinite(f.min)&&Number.isFinite(f.max)&&f.min<f.max&&Number.isFinite(f.step)&&f.step>0,'范围 '+f.key)
    check(['global','side'].includes(f.scope),'参数作用域')
    keys.add(f.key)
  }
  if(m.majorMuscles!==undefined){
    const ids=m.majorMuscles
    check(Array.isArray(ids)&&ids.every(k=>typeof k==='string'&&k.trim())&&new Set(ids).size===ids.length,'主要肌群')
  }
  validateDisplay(m,check)
  const listed=m.menu.flatMap(g=>g.ids)
  check(new Set(listed).size===listed.length&&listed.includes(m.initial)&&listed.includes('custom')&&m.initial!=='custom','预设菜单')
  for(const id of listed) {
    check(Object.hasOwn(m.presets,id)&&m.presets[id].name,'预设 '+id)
    const p=m.validate({version:m.version,parameters:m.makePreset(id)})
    for(const f of m.fields)for(const obj of f.scope==='side'?[p.l,p.r]:[p]){
      const val=obj?.[f.key]
      check(f.options?f.options.some(o=>o.value===val):Number.isFinite(val)&&val>=f.min&&val<=f.max,id+'.'+f.key)
    }
  }
  return Object.freeze(m)
}
export const storageKey=m=>'motionlab.custom.'+m.id
export function encode(m,parameters,time,extras={}){
  const data={...extras,motionId:m.id,version:m.version,parameters,time}
  return {...data,parameters:decode(m,data).parameters}
}
export function decode(m,data){
  if(!data||typeof data!=='object'||(data.motionId!==m.id&&
     !(data.motionId===undefined&&m.legacy?.versions.includes(data.version))))
    throw Error('方案与当前动作不匹配，请先切换动作')
  if(data.version!==m.version&&!m.legacy?.versions.includes(data.version))throw Error('方案版本不兼容')
  const time=data.time
  if(time!==undefined&&(!Number.isFinite(time)||time<0||time>1))throw Error('动作进度无效')
  return {parameters:m.validate(data),time,extra:m.readExtra?.(data),notice:m.notice?.(data)}
}
export function phaseIndex(m,t){
  return t===1?m.phases.length-1:m.phases.findIndex(p=>t<p.end)
}
export function stepTime(m,t,direction){
  const times=[0,...m.phases.filter(p=>p.keyframe).map(p=>p.target),1]
  return direction<0?(times.reverse().find(x=>x<t-.001)??0):(times.find(x=>x>t+.001)??1)
}
