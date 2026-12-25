// Prescribed poses for comparison. All scenarios share one validated body and load.
const option=(id,name,note,patch={},at,cam)=>({id,name,note,patch,at,cam})
const squat=[
 ['常见问题',[
  option('inward','膝盖内扣','双脚不动，观察下蹲时双膝向内靠拢。',{inward:14},.5,'front'),
  option('rise','先抬屁股','起身时膝盖提前后撤，比较髋和肩上升的速度。',{rise:7},.65,'side'),
  option('extend','过度挺腰','保持杠位，观察腰背曲度向伸展位变化。',{extend:100},.5,'side'),
  option('left','重心偏左','骨盆和杠铃同步左移 5 cm，比较左右腿的张力。',{},.5,'front'),
  option('forward','膝盖前移','小腿前倾目标增至 43°，观察膝髋分工。',{},.5,'side'),
  option('lean','躯干前倾','减少膝前移，让髋部后坐，观察上身角度。',{shin:27},.5,'side')]],
 ['站姿与杠位',[
  option('wide','宽站距','双脚相距 56 cm，脚尖外展 32°，小腿前倾目标 31°。',{},.5,'front'),
  option('narrow','窄站距','双脚相距 30 cm，脚尖外展 10°。',{stance:30,toe:10},.5,'front'),
  option('low','低杠深蹲','下移杠位，握距增至 82 cm，减少膝前移。'),
  option('half','半蹲','下蹲深度改为 60°，比较同一动作进度下的用力。'),
  option('deep','加深下蹲','下蹲深度增至 103°，保持高杠。',{depth:103}),
  option('toe','脚尖外展','站距不变，脚尖外展增至 32°。',{toe:32},.5,'front')]]
]
const bench=[
 ['常见问题',[
  option('open','肘部外展','开肘偏好增至 80°，看肘部如何靠近肩线。',{},.5,'iso'),
  option('tucked','肘部内收','开肘偏好降至 35°，观察手肘与躯干的距离。',{},.5,'above'),
  option('shrug','推起耸肩','推起时肩胛额外上提，观察肩带与胸肌。',{},.78),
  option('diff','左肩前移','仅减少左肩胛后缩，比较两侧胸肌张力。'),
  option('wristBack','手腕后折','双侧手腕背伸增至 55°，观察杠铃与前臂的位置。',{arm:{palm:55}},.5,'side'),
  option('neutralScapula','肩胛未后收','双肩胛保持零后缩，观察推举过程中的差异。',{},.5,'back')]],
 ['握距与姿势',[
  option('narrow','窄握','握距缩至 48 cm，观察肘部和肱三头肌。',{},.5,'head'),
  option('medium','中等握距','握距改为 66 cm，其他设置与参考一致。',{grip:66},.5,'head'),
  option('wide','宽握','握距增至 84 cm，观察胸肌和三角肌。',{},.5,'head'),
  option('touch','落点下移','触胸点向脚侧移动 7 cm。',{touch:16},.5,'side'),
  option('wrist','手腕直立','腕背伸改为 0°，观察腕部姿态。',{},.5,'side'),
  option('still','固定肩胛','全程保持肩胛后缩 10°，对照推起阶段。',{},.8,'back')]]
]
const pull=sumo=>[
 ['常见问题',[
  option('round','弯腰起拉','腰椎额外屈曲 16°、胸椎 10°，锁定时逐渐回正。',{lumbar:16,thoracic:10},.1,'side'),
  option('lumbar','腰椎屈曲','只增加腰椎屈曲 16°，观察腰背和髋部。',{lumbar:16},.1,'side'),
  option('thoracic','上背弓起','只增加胸椎屈曲 14°，腰椎保持参考设置。',{thoracic:14},.1,'side'),
  option('far','杠铃离身','起拉时杠心距踝 14 cm，比参考远 3 cm。',{distance:14},.1,'side'),
  option('high','臀位偏高','抬高起拉髋位，观察离地时的膝角和背部。',{},.1,'side'),
  option('low','臀位偏低','降低起拉髋位，观察离地时的膝角和背部。',{},.1,'side')]],
 ['握距与站姿',[
  option('spread','宽站距','双脚相距 '+(sumo?84:38)+' cm，脚尖角度不变。',{stance:sumo?84:38},.1,'front'),
  option('close','窄站距','双脚相距 '+(sumo?62:24)+' cm，脚尖角度不变。',{stance:sumo?62:24},.1,'front'),
  option('gripOut','宽握','双手握距增至 '+(sumo?48:70)+' cm。',{grip:sumo?48:70}),
  option('gripIn','窄握','双手握距缩至 '+(sumo?36:52)+' cm。',{grip:sumo?36:52}),
  option('left','起拉偏左','杠铃与骨盆一起左移，锁定时回正。',{},.1,'front'),
  option('toe','脚尖外展','脚尖外展增至 '+(sumo?50:20)+'°。',{toe:sumo?50:20},.1,'front')]]
]
export const library={squat,bench,deadlift:pull(false),'sumo-deadlift':pull(true),
 'elbow-demo':[['动作幅度',[option('short','小幅屈肘','只屈肘 45°，比较前臂力臂。',{},.5),option('full','大幅屈肘','旋转至 120°，比较手部高度。',{angle:120},.5)]]]}
export const reference={squat:'高杠深蹲',bench:'卧推 · 76 cm',deadlift:'传统硬拉','sumo-deadlift':'相扑硬拉','elbow-demo':'屈肘 100°'}
export const cases=id=>[option('base',reference[id],'参考动作'),...library[id].flatMap(([,rows])=>rows)]
export const loadKg=id=>id==='elbow-demo'?5:100
export function parameters(m,scene){
 const p=m.makePreset(Object.hasOwn(m.presets,scene.id)?scene.id:m.initial)
 const {arm,...patch}=scene.patch
 if(arm)for(const k of ['l','r'])Object.assign(p[k],arm)
 return m.validate({version:m.version,parameters:Object.assign(p,patch)})
}
