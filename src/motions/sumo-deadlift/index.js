import {definePull} from '../../families/deadlift/package.js'
export default definePull({
 majorMuscles:[
  'gluteus_maximus','gluteus_medius','rectus_femoris','adductor_magnus',
  'adductor_longus','biceps_femoris_long','erector_spinae','transversus_abdominis',
  'internal_oblique','external_oblique','latissimus_dorsi','trapezius',
  'flexor_carpi_radialis','extensor_carpi_radialis_longus'
 ],
 id:'sumo-deadlift',name:'相扑硬拉',icon:'sumo',order:4,
 normal:{track:'steady',kneeStart:55,hip:51,distance:11,stance:74,toe:40,grip:42,shift:0},
 ranges:{hip:[43,57],distance:[9,15],stance:[60,84],toe:[25,55],grip:[36,48],shift:[-4,4]},
 presets:{
  standard:{name:'相扑站姿',hint:'髋高 51 cm，双手在膝内。以原版起拉为基准，比较后侧链和合重心。'},
  wide:{name:'宽站距',hint:'站距增至 84 cm，脚尖外展 48°。观察锁定高度。',set:{stance:84,toe:48}},
  narrow:{name:'窄相扑',hint:'站距缩到 62 cm，脚尖外展 30°。',set:{stance:62,toe:30}},
  low:{name:'低髋起拉',hint:'只降低起拉髋位，比较躯干前倾与屈膝角。',set:{hip:44}},
  high:{name:'高髋起拉',hint:'只升高起拉髋位，观察髋膝联动。',set:{hip:56}},
  legacy:{name:'原版起拉',hint:'V47 的髋高、杠距、膝位和原始轨迹，用于对照。',set:{hip:49,distance:10,track:'original'}},
  left:{name:'起拉左移',hint:'起拉时骨盆与杠铃左移 4 cm，锁定时回正。',set:{shift:4}}
 }
})
