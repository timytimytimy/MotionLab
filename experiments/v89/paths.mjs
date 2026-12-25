import {readFileSync} from 'node:fs'
import {compileHuman} from '../../src/simulation/contract.js'
import {scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
import {unit} from '../../src/biomechanics/human/leg/contractile.js'
import {bundles} from '../../src/biomechanics/human/leg/index.js'
import tendons from '../../src/biomechanics/human/leg/tendons.json' with {type:'json'}
const s=compileHuman({}).personal.scale
let activeNm=0,passiveNm=0
let diff=0,len=0,n=0,worst,negative=0,old=0
for(const line of readFileSync(process.argv[2],'utf8').trim().split('\n')){
 const [x,a,k,L,m,P,F,prev]=JSON.parse(line)
 const leg={arms:[],capacity:[],passive:[],pathLengths:[]}
 const g=scaledLeg(leg,[x,a,90,0],s),p=g.paths[k]
 const idx=bundles.indexOf(k)
 const [peak,T,O]=tendons.paths[k]
 const u=unit(idx,p.length,T*g.ratios[idx],O*g.ratios[idx],peak,peak,peak)
 const active=-p.arms[0]*(u.full-u.idle),passive=-p.arms[0]*u.idle
 activeNm=Math.max(activeNm,Math.abs(active-F))
 passiveNm=Math.max(passiveNm,Math.abs(passive-P))
 if(a===0&&k==='bflh'&&x%30===0)console.log(x,'active,passive Nm',F,P,active,passive)
 const d=Math.abs(-p.arms[0]-m)
 if(d>diff)worst=[x,a,k,g.paths[k].branch,m,-p.arms[0]]
 diff=Math.max(d,diff)
 len=Math.max(len,Math.abs(p.length-L))
 n++;negative+=+(p.arms[0]>0);old+=+(prev<0)
 if(a===0&&k==='semimem'&&x%30===0){
  const slack=bundles.flatMap((id,i)=>{
   const [f,t,o]=tendons.paths[id],v=unit(i,leg.pathLengths[i],t,o,f,f,f)
   const r=v.read(v.full)
   return r.slackM>.0001&&Math.abs(leg.arms[i][0])>.001?[[id,Math.round(v.full),Math.round(1000*r.slackM)]]:[]
  })
  console.log(x,'slack',slack)
 }
}
console.log({n,diff,len,worst,negative,old,activeNm,passiveNm})
if(n!==384||negative||!(len<.0003&&diff<.0005))throw Error('posterior path regression')
if(!(activeNm<.2&&passiveNm<.2))throw Error('posterior moment regression')
