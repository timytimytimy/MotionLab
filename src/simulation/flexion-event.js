import {pressureTarget} from './spine.js'
import {columnProblem,tissue} from './column.js'
const rad=Math.PI/180,clamp=x=>Math.max(0,Math.min(1,x))
const smooth=x=>clamp(x)**2*(3-2*clamp(x))
// Perturbation about a prescribed pull, one sagittal rotational DOF.
// Integrate at 5 ms, independent of playback speed, seeking or frame cache.
export function eventHistory(input,geometry){
 const {kg,onset,loss,initial,pressure,power}=input
 const states=[]
 let angle=0,speed=0,fatigue=initial/100,demand=0,acc=0
 const dt=.005,inertia=3+kg*.045
 for(let i=0;i<=800;i++){
  const seconds=i*dt
  const pulse=smooth((seconds-onset)/.09)*(1-smooth((seconds-onset-.26)/.44))
  const brace=loss/100*pulse
  const actual=pressure*(1-brace)*(1-.35*fatigue)
  if(i%8===0){
   const g=geometry(seconds/4)
   demand=Math.max(0,columnProblem(g,pressureTarget(actual)).rows[1].active)
  }
  const limit=550*power*(1-fatigue)*(1-.48*brace)
  const utilization=clamp(demand/Math.max(1,limit))
  const drive=Math.max(0,demand-limit)+.29*brace*demand
  const stiffness=125+18*actual+205*(1-fatigue)*(1-brace)
  const restoring=tissue(1,angle/rad,0).passive
  acc=(drive-stiffness*angle-2*.73*Math.sqrt(stiffness*inertia)*speed-restoring)/inertia
  if((angle<=0&&acc<0)||(angle>=24*rad&&acc>0))acc=0
  states.push({seconds,fatigue,pressure:actual,extra:angle/rad,speed,inertia:inertia*acc,brace,stiffness,drive,limit})
  fatigue=clamp(fatigue+dt*(.065*utilization**2*(1-fatigue)-.035*(1-utilization)*fatigue))
  speed+=dt*acc
  angle+=dt*speed
  if(angle<0||angle>24*rad){angle=Math.max(0,Math.min(24*rad,angle));speed=0}
 }
 return states
}
