// The runtime is supplied by the host. Never import it into the UI or engine.
// A task owns the controls. Only MuJoCo updates qpos, qvel and contact forces.
export function simulate(mj,xml,task){
 const m=mj.MjModel.from_xml_string(xml)
 let d,buffer
 try{
  d=new mj.MjData(m)
  buffer=new mj.DoubleBuffer(6)
  mj.mj_forward(m,d)
  const dt=m.opt.timestep
  const ticks=t=>{
   const n=Math.round(t/dt)
   if(!Number.isSafeInteger(n)||n<0||Math.abs(n*dt-t)>1e-9)throw RangeError('采样点必须与时间步对齐')
   return n
  }
  const stride=ticks(task.period),start=ticks(task.settle),last=ticks(task.duration)
  if(!stride||last%stride)throw RangeError('采样间隔无效')
  const {apply,sample}=task.bind(m,d,dt)
  const rows=[]
  const acceleration=id=>{
   // Body inertial frame at COM, expressed in world axes. Includes -gravity.
   mj.mj_objectAcceleration(m,d,1,id,buffer,0)
   return buffer.GetView().slice()
  }
  for(let i=-start;i<=last;i++){
   apply(d,i)
   if(i>=0&&i%stride===0){
    mj.mj_forward(m,d)
    mj.mj_rnePostConstraint(m,d)
    if(!d.qacc.every(Number.isFinite)||Math.abs(d.time-(i+start)*dt)>1e-7)
     throw Error('动力学积分中断')
    rows.push(sample(d,i*dt,acceleration))
   }
   if(i!==last)mj.mj_step(m,d)
  }
  return rows
 }finally{buffer?.delete();d?.delete();m.delete()}
}
