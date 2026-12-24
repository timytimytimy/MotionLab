import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import m from '../../src/motions/squat/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const p={height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03}
for(const f of analyzeTrial(m,recordTrial(m,m.makePreset('left'),p,100))){
 if(f.index===18){
 const b=f.simulation.motor
 console.log(JSON.stringify({knee:b.ledger.find(k=>k.axis==="l.knee"),q:f.personalQ.l,scale:f.personal.scale,target:b.l.target,forces:b.forces.slice(0,40),act:b.state.a.slice(0,40),kg:f.personal.mass.kg}))
 break
 }
}
