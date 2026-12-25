import {elbowCapacity,longHeadRadius} from './physical.js'
import {bodyProfile as mass} from './mass.js'
import tendonData from './leg/tendons.json' with {type:'json'}
import atlas from './leg/physiology.json' with {type:'json'}

if(tendonData.source!==atlas.sha256)throw Error('肌腱与下肢路径的来源不一致')
// Reference anatomy. Radii of gyration in principal segment frames (m).
// Shoulder rows: identifier, label, F0 (N), thorax-relative origin (m),
// distance down humerus (m), optional elbow moment arm (m).
const radii={
 pelvis:[.10,.12,.12],
 spine:[.083,.106,.093],
 neck:[.091,.08,.091],
 thigh:[.14,.06,.14],
 knee:[.02,.02,.02],
 shin:[.125,.04,.125],
 foot:[.065,.065,.04],
 upperArm:[.09,.04,.09],
 forearm:[.08,.03,.08],
 hand:[.035,.03,.035],
}
const shoulder=[
 ['pectoralis_major_sternocostal','胸大肌胸肋部',2000,-.13,-.07,.10,.075],
 ['pectoralis_major_clavicular','胸大肌锁骨部',1100,-.085,.012,.08,.07],
 ['deltoid_anterior','三角肌前束',1350,-.025,.025,.046,.12],
 ['deltoid_lateral','三角肌中束',1500,.038,.042,0,.12],
 ['supraspinatus','冈上肌',750,.028,.032,-.015,.052],
 ['coracobrachialis','喙肱肌',600,-.035,0,.043,.115],
 ['deltoid_posterior','三角肌后束',1250,-.05,.014,-.056,.12],
 ['latissimus_dorsi','背阔肌',2000,-.12,-.22,-.07,.065],
 ['teres_major','大圆肌',900,-.06,-.07,-.06,.057],
 ['biceps_brachii_long','肱二头肌长头',elbowCapacity.biceps_brachii_long,0,.023,.025,.07,.04],
 ['triceps_long','肱三头肌长头',elbowCapacity.triceps_long,0,-.03,-.026,.09,-longHeadRadius],
]
export const anatomy=Object.freeze({
 id:'studio-reference/1',mass,radii,shoulder,tendons:tendonData.paths,
 domains:atlas.grids,coordinates:atlas.axes
})
