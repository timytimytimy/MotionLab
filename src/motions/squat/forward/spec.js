import {prepared} from '../wasm/prepared.js'
import basis from '../wasm/basis.json' with {type:'json'}
import {cavity} from '../../../biomechanics/human/spine.js'
import {massKg,rad} from '../geometry.js'

// Capture one initial pose. No future angles, path, speed or measured force trace.
export function initialState(p,g,loss=.2){
 if(p.shift||p.grip!==(p.rack==='high'?76:82))throw Error('需要对称站姿和标准握距（高杠 76、低杠 82 cm）')
 if(![0,.1,.2].includes(loss))throw RangeError('松弛幅度无效')
 const {H,K,A}=g.legs.l
 const neutral={rack:p.rack,pitch:g.pitch/rad,pressure:cavity({wall:.5,diaphragm:.5,floor:.5}).pressure,ab:.15}
 const solver=prepared(basis),base=solver.trunk(neutral)
 const reduced=solver.trunk({...neutral,ab:.05})
 if(base.error||reduced.error)throw Error('初始躯干能力不足')
 const strength=base.gain/base.perNm
 const control={back:strength*base.drive,ab:(base.drive-reduced.drive)*strength,
  pressureArm:basis.spine.pr/base.perNm,neutral,drive:base.drive,strength}
 return {hip:g.hip.toArray(),H:H.toArray(),K:K.toArray(),A:A.toArray(),toe:g.toe,
  bar:g.bar.toArray(),pitch:g.pitch,kg:massKg,body:g.contact.body.map(([m,p])=>[m,p.toArray()]),control,loss}
}
