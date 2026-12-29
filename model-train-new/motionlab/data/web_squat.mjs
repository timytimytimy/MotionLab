// The editor owns timing, asymmetric descent/ascent, knee sweep and two-link IK.
// This bridge only maps body measurements, axes and units. No training imports.
import {readFileSync} from 'node:fs'
import {duration, geometry} from '../../../src/motions/squat/geometry.js'
import {physics} from '../../../src/biomechanics/human/physical.js'

const {body, style} = JSON.parse(readFileSync(0,'utf8'))
const dims = {thigh:body.thigh, shin:body.shin, halfHip:body.halfHip,
  torsoScale:body.torsoScale, footScale:body.ankleHeight/physics.ankle}
const controls = {shift:0, rack:'high', balance:0, ...style,
  stance:body.ankleWidth*100, toe:body.toe}
const options = {massKg:0, unloadedReference:true, footScale:dims.footScale, torsoScale:dims.torsoScale}
const xyz = p => [p.z,p.x,p.y] // Web left/up/forward -> native forward/left/up
const ticks = duration*100
const frames = Array.from({length:ticks+1}, (_,i)=>{
  const g=geometry(controls,i/ticks,dims,options)
  if(g.contact.carried!==0 || g.contact.plateN!==0) throw Error('Unexpected external load')
  const markers=['H','K','A'].flatMap(k=>['r','l'].map(s=>xyz(g.legs[s][k])))
  if(!markers.flat().every(Number.isFinite)) throw Error('Unreachable Web movement')
  return {markers,f:g.f,pitch:g.pitch,knee:g.legs.r.kneeAngle}
})
process.stdout.write(JSON.stringify({revision:physics.revision,duration,frames}))
