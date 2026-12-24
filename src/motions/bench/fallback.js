import {curve} from '../../../packages/engine/pchip.js'
import samples from './fallback-knots.json' with {type:'json'}

const axes=['grip','touch','stop','palm','flare','travel','retract']
const limits=[[46,84],[9,23],[0,15],[0,90],[35,80],[0,10],[-15,20]]
const grid=Array.from({length:241},(_,j)=>128*Math.min(1,Math.max(0,1-j/240/.46,(j/240-.56)/.44)))
const cache=new Map()
function params(p){
  if(!p?.r||!p.l||typeof p.follow!=='boolean'||!Number.isInteger(p.anchor)||p.anchor<0||p.anchor>90)return null
  if(['palm','flare','travel','retract','up','lift','shrug'].some(k=>p.r[k]!==p.l[k])||
     p.r.up!==4||p.r.lift!==0||p.r.shrug!==0)return null
  const row=axes.map((k,i)=>i<3?p[k]:p.r[k])
  if(!row.every((v,i)=>Number.isInteger(v)&&v>=limits[i][0]&&v<=limits[i][1]))return null
  // With a fixed contact target the unused anchor must not affect the cache.
  return [...row,p.follow?p.anchor:p.r.palm]
}
import fixed from './fixed-knots.json' with {type:'json'}
const cases=[...fixed,...samples].map(s=>({input:params(s.parameters),points:s.points}))
function neighbors(row){
  let low=null,high=null,axis=-1
  for(const c of cases){
    const changed=row.flatMap((v,i)=>v===c.input[i]?[]:[i])
    if(!changed.length)return [c,c,0]
    if(changed.length!==1||changed[0]===axes.length)continue
    const i=changed[0]
    if(axis!==-1&&axis!==i)continue
    axis=i
    if(c.input[i]<row[i]&&(!low||c.input[i]>low.input[i]))low=c
    if(c.input[i]>row[i]&&(!high||c.input[i]<high.input[i]))high=c
  }
  if(!low||!high)return null
  return [low,high,(row[axis]-low.input[axis])/(high.input[axis]-low.input[axis])]
}
export function exactFallback(p){
  const row=params(p)
  return !!row&&cases.some(c=>row.every((v,i)=>c.input[i]===v))
}
export function fallbackFrames(p){
  const input=params(p)
  if(!input)return null
  const key=input.join(',')
  const prior=cache.get(key)
  if(prior){
    cache.delete(key);cache.set(key,prior)
    return prior
  }
  const pair=neighbors(input)
  if(!pair)return null
  const [a,b,t]=pair
  const left=curve(a.points,grid)
  const right=a===b?left:curve(b.points,grid)
  const frames=left.map((row,i)=>row&&right[i]?row.map((v,k)=>Math.round((v+t*(right[i][k]-v))*1e5)/1e5):null)
  if(cache.size>=12)cache.delete(cache.keys().next().value)
  cache.set(key,frames)
  return frames
}
