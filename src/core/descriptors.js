// Plain data and pure callbacks only. Shared by the build, tests and presentation.
export function validateDisplay(m,check){
  const d=m.display
  if(!d)return // Existing v1 packages can still supply all of their own slots.
  const fields=new Map(m.fields.map(f=>[f.key,f]))
  const ids=(list,kind)=>{
    const keys=new Set()
    for(const item of list??[]){
      check(/^[a-z][\w-]*$/.test(item.id)&&!keys.has(item.id)&&item.label,kind+' '+item.id)
      keys.add(item.id)
    }
    return keys
  }
  const groups=ids(d.groups,'参数组')
  for(const f of m.fields)check(groups.has(f.group),'未声明参数组 '+f.group)
  ids(d.metrics,'指标')
  for(const x of d.metrics??[])check((x.curve===undefined||typeof x.curve==='function')&&typeof x.read==='function'&&Number.isInteger(x.digits??1)&&
    (x.digits??1)>=0&&(x.digits??1)<=6,'指标读数 '+x.id)
  ids(d.cameras,'机位')
  for(const x of d.cameras??[])check(x.pose?.length===5&&x.pose.every(Number.isFinite)&&x.pose[2]>0,'机位坐标 '+x.id)
  ids(d.objects,'场景对象')
  ids(d.muscles,'肌群')
  for(const x of d.muscles??[])check(x.meshes?.length&&x.meshes.every(k=>typeof k==='string'&&k),'肌群网格 '+x.id)
  const keys=new Set()
  const quick=d.quick??(d.inspector?m.fields:[])
  for(const item of quick){
    const f=fields.get(item.key)
    check(f&&!keys.has(item.key),'快捷参数 '+item.key)
    keys.add(item.key)
    if(f.options){check(f.scope==='global'&&item.min==null&&item.max==null,'选项型快捷参数 '+item.key);continue}
    const min=item.min??f.min,max=item.max??f.max
    check(min>=f.min&&min<max&&max<=f.max,'快捷范围 '+item.key)
  }
  if(d.inspector){
    check(d.parts&&quick.length>0&&d.customChart,'负荷对比缺少部位、曲线或快捷参数')
    if(d.inspector.regions){
      const ids=new Set((d.muscles??[]).map(x=>x.id))
      for(const {label,keys,preview=keys.length,note} of d.inspector.regions){
        check(label&&Number.isInteger(preview)&&preview>=0&&preview<=keys.length&&(keys.length||note),'肌群分组 '+label)
        for(const key of keys)check(ids.delete(key),'重复或未知肌群 '+key)
      }
      check(!ids.size,'未分组的肌群 '+[...ids].join('、'))
    }
  }
  for(const [name,part] of Object.entries(d.parts??{})){
    check(part.name&&part.keys?.length&&part.keys.every(k=>fields.has(k)&&!fields.get(k).options),'控制点 '+name)
  }
  if(d.parts)check(typeof d.anchor==='function','控制点位置')
}

export function metricText(metric,frame,side){
  const n=metric.read(frame,side)
  return Number.isFinite(n)?n.toFixed(metric.digits??1)+(metric.unit??''):'—'
}

export function quickFields(m){
  return (m.display?.quick??(m.display?.inspector?m.fields.map(({key})=>({key})):[])).map(item=>({...m.fields.find(f=>f.key===item.key),...item}))
}
