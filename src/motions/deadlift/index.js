import {definePull} from '../../families/deadlift/package.js'
export default definePull({
 id:'deadlift',name:'传统硬拉',icon:'pull',order:3,
 normal:{hip:56,distance:10,stance:32,toe:10,grip:56,shift:0},
 ranges:{hip:[49,64],distance:[9,15],stance:[22,38],toe:[0,22],grip:[52,72],shift:[-4,4]},
 presets:{
  standard:{name:'常规站姿',hint:'双手在双腿外侧。切到侧面，比较起拉和锁定时的髋力臂。'},
  high:{name:'高髋起拉',hint:'只升高起拉髋位，观察躯干前倾和膝角。',set:{hip:63}},
  low:{name:'低髋起拉',hint:'降低起拉髋位，观察离地时髋膝角度。',set:{hip:49}},
  wideGrip:{name:'宽握距',hint:'握距增至 70 cm，观察杠铃行程。',set:{grip:70}},
  forward:{name:'杠铃前移',hint:'起拉时杠心前移 4 cm，观察髋与踝外力矩。',set:{distance:14}},
  left:{name:'起拉左移',hint:'起拉时骨盆与杠铃左移 3 cm，锁定时回正。',set:{shift:3}}
 }
})
