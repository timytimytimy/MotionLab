// Prescribed poses for comparison. All scenarios share one validated body and load.
const option=(id,name,note,patch={},at,cam)=>({id,name,note,patch,at,cam})
// Scene ids are stable across category and label changes.
const squat=[
 ['常见问题',[
  option('inward','膝盖内扣','双脚不动，观察下蹲时双膝向内靠拢。',{inward:14},.5,'front'),
  option('rise','先抬屁股','起身时膝盖提前后撤，比较髋和肩上升的速度。',{rise:7},.65,'side'),
  option('buttWink','骨盆眨眼','从侧面看，快蹲到底时骨盆向后卷，起身后回正。演示中腰椎额外屈曲 12°。',{wink:12},.5,'side'),
  option('extend','过度挺腰','保持杠位，观察腰背曲度向伸展位变化。',{extend:100},.5,'side'),
  option('left','髋杠偏左','骨盆和杠铃同步左移 5 cm，比较左右腿的张力。',{},.5,'front'),
  option('drift','杠铃前移','底部杠心从踝前 4 cm 移至 8 cm。看杠与脚的位置及躯干角度。',{balance:8},.5,'side'),
  option('collapse','起身膝内扣','下降过程不变，起身前段双膝向内收，再逐渐回正。',{cave:12},.66,'front')]],
 ['站姿杠位',[
  option('wideOnly','宽站距深蹲','只将站距从 40 增至 56 cm，脚尖仍外展 20°。',{stance:56},.5,'front'),
  option('narrowOnly','窄站距深蹲','只将站距缩至 30 cm，脚尖仍外展 20°。',{stance:30},.5,'front'),
  option('toe','脚尖外展','站距不变，脚尖外展增至 32°。',{toe:32},.5,'front'),option('straight','脚尖朝前','站距仍为 40 cm，双脚外展角改为 0°。',{toe:0},.5,'front'),
  option('lowOnly','低杠深蹲','只下移杠位，保持握距和下肢设置，观察躯干。',{rack:'low'},.5,'side'),
  option('gripWide','宽握高杠','握距由 76 增至 92 cm，比较肩带和上背。',{grip:92},.5,'back')]],
 ['深度姿态',[
  option('forward','膝盖前移','小腿前倾目标增至 43°，观察膝髋分工。',{},.5,'side'),
  option('lean','躯干前倾','减少膝前移，让髋部后坐，观察上身角度。',{shin:27},.5,'side'),
  option('half','半蹲','下蹲深度改为 60°，比较同一动作进度下的用力。'),
  option('deep','加深下蹲','下蹲深度增至 103°，保持高杠。',{depth:103}),
  option('parallel','平行蹲','大腿矢状面投影与地面平行，观察与参考深度的差别。',{depth:90},.5,'side'),
  option('right','髋杠偏右','底部骨盆和杠铃同时右移 5 cm，对照左右侧。',{shift:-5},.5,'front')]],
 ['动作组合',[
  option('wide','宽站外八','双脚相距 56 cm，脚尖外展 32°，小腿前倾目标 31°。',{},.5,'front'),
  option('narrow','窄站小外八','双脚相距 30 cm，脚尖外展 10°。',{stance:30,toe:10},.5,'front'),
  option('low','低杠髋主导','下移杠位，握距增至 82 cm，减少膝前移。'),
  option('lowWide','低杠宽站','低杠、54 cm 站距、脚尖外展 30°，握距 82 cm，小腿前倾 31°。',{rack:'low',stance:54,toe:30,shin:31,grip:82},.5,'side'),
  option('riseCave','抬臀＋内扣','起身膝盖提前后撤并向内收。可用「先抬屁股」作对照。',{rise:7,cave:12},.66,'iso'),
  option('leanDrift','前倾＋前移','减少膝前移，同时将杠心移至踝前 8 cm，观察髋和背。',{shin:27,balance:8},.5,'side')]]]
const bench=[
 ['常见问题',[
  option('open','开肘卧推','开肘偏好增至 80°，看肘部如何靠近肩线。',{},.5,'iso'),
  option('tucked','夹肘卧推','开肘偏好降至 35°，观察手肘与躯干的距离。',{},.5,'above'),
  option('shrug','推起耸肩','推起时肩胛额外上提，观察肩带与胸肌。',{},.78),
  option('wristBack','手腕后折','双侧手腕背伸增至 55°，观察杠铃与前臂的位置。',{arm:{palm:55}},.5,'side'),
  option('diff','左肩前移','仅减少左肩胛后缩，比较两侧胸肌张力。'),
  option('uneven','单侧开肘','左侧开肘偏好 80°、右侧 55°，从上方看双肘轨迹。',{left:{flare:80},right:{flare:55}},.5,'above')]],
 ['握距落点',[
  option('narrow','窄距卧推','握距缩至 48 cm，观察肘部和肱三头肌。',{},.5,'head'),
  option('medium','中等握距','握距改为 66 cm，其他设置与参考一致。',{grip:66},.5,'head'),
  option('wide','宽距卧推','握距增至 84 cm，观察胸肌和三角肌。',{},.5,'head'),
  option('touch','落点下移','触胸点向脚侧移动 7 cm。',{touch:16},.5,'side'),
  option('short','短程卧推','底部抬高 8 cm，比较相同进度下的肩肘位置。',{stop:8},.5,'side'),
  option('spoto','近胸悬停','最低点比参考高 2 cm，观察底部停留。并未模拟胸部反弹。',{stop:2},.5,'side')]],
 ['肩胛手腕',[
  option('neutralScapula','肩胛未后收','双肩胛保持零后缩，观察推举过程中的差异。',{},.5,'back'),
  option('still','固定肩胛','全程保持肩胛后缩 10°，对照推起阶段。',{},.8,'back'),
  option('wrist','手腕直立','腕背伸改为 0°，观察腕部姿态。',{},.5,'side'),
  option('protract','肩胛前伸','双侧肩胛前伸 5°，全程不变，比较肩带负荷。',{arm:{retract:-5,travel:0}},.5,'back'),
  option('depress','肩胛下沉','双侧肩胛下沉 6°，后缩参数不变。',{arm:{lift:-6}},.5,'back'),
  option('oneWrist','单腕后折','左腕背伸增至 48°，右腕不变，查看两侧前臂。',{left:{palm:48}},.5,'head')]],
 ['动作组合',[
  option('narrowTuck','窄握＋夹肘','握距 48 cm、开肘偏好 45°。点下方箭头选窄距卧推作参考，单看夹肘的影响。',{grip:48,arm:{flare:45}},.5,'above'),
  option('narrowOpen','窄握＋开肘','握距 48 cm、开肘偏好 80°，观察前臂方向。',{grip:48,arm:{flare:80}},.5,'head'),
  option('wideOpen','宽握＋开肘','握距 84 cm、开肘偏好 80°，对照宽距卧推。',{grip:84,arm:{flare:80}},.5,'above'),
  option('wideTuck','宽握＋夹肘','握距 84 cm、开肘偏好 50°，看腕肘相对位置。',{grip:84,arm:{flare:50}},.5,'head'),
  option('tuckLow','夹肘低落点','开肘偏好 45°、落点距肩线 16 cm，比较肩与肘。',{touch:16,arm:{flare:45}},.5,'side'),
  option('shrugOpen','开肘＋耸肩','开肘偏好 80°，推起额外上提 15°、上回旋 10°。',{arm:{flare:80,shrug:15,up:10}},.78,'iso')]]]
const pull=sumo=>{
 const hip=sumo?56:63,low=sumo?44:49,stance=sumo?84:38,toe=sumo?50:20
 return [
 ['常见问题',[
  option('round','弯腰起拉','腰椎额外屈曲 16°、胸椎 10°，锁定时逐渐回正。',{lumbar:16,thoracic:10},.1,'side'),
  option('posteriorTilt','骨盆后倾','从侧面看，起拉时骨盆比同姿势参考向后转 8°，伸髋时逐渐回正。对比臀部和腰背张力。',{posteriorTilt:8},.04,'side'),
  option('far','杠铃离身','起拉时杠心距踝 14 cm，比参考远 3 cm。',{distance:14},.1,'side'),
  option('high','臀位偏高','抬高起拉髋位，观察离地时的膝角和背部。',{},.1,'side'),
  option('low','臀位偏低','降低起拉髋位，观察离地时的膝角和背部。',{},.1,'side'),
  option('inward','起拉膝内扣','双脚位置不变，起拉双膝内收，随伸膝还原。观察正面膝轨迹。',{inward:12},.1,'front'),
  option('rise','先抬臀再拉','预紧时髋先上升 3 cm，杠仍在地面，随后从较高髋位起拉。',{preRise:3},.04,'side')]],
 ['握距站姿',[
  option('spread','宽站距','双脚相距 '+(sumo?84:38)+' cm，脚尖角度不变。',{stance:sumo?84:38},.1,'front'),
  option('close','窄站距','双脚相距 '+(sumo?62:24)+' cm，脚尖角度不变。',{stance:sumo?62:24},.1,'front'),
  option('gripIn','窄握','双手握距缩至 '+(sumo?36:52)+' cm。',{grip:sumo?36:52}),
  option('gripOut','宽握','双手握距增至 '+(sumo?48:70)+' cm。',{grip:sumo?48:70}),
  option('toe','脚尖外展','脚尖外展增至 '+(sumo?50:20)+'°。',{toe:sumo?50:20},.1,'front'),
  option('lessToe',sumo?'小角度外展':'脚尖朝前',sumo?'只将双脚外展角减到 25°，站距不变。':'双脚改为朝正前方，站距不变。',{toe:sumo?25:0},.1,'front')]],
 ['起拉姿态',[
  option('lumbar','腰椎屈曲','只增加腰椎屈曲 16°，观察腰背和髋部。',{lumbar:16},.1,'side'),
  option('thoracic','上背弓起','只增加胸椎屈曲 14°，腰椎保持参考设置。',{thoracic:14},.1,'side'),
  option('left','起拉偏左','杠铃与骨盆一起左移，锁定时回正。',{},.1,'front'),
  option('right','起拉偏右','骨盆和杠铃同时向右移 3 cm，锁定回正。',{shift:-3},.1,'front'),
  option('kneesFwd','膝盖靠前','起始膝中心目标改为踝前 80 mm，观察膝杠相对位置。',{kneeStart:80},.1,'side'),
  option('kneesBack','膝盖靠后','起始膝中心目标改为踝前 40 mm，比较背部和髋部。',{kneeStart:40},.1,'side')]],
 ['动作组合',[
  option('hipRound','高臀＋弯腰','髋高 '+hip+' cm，腰椎额外屈曲 16°、胸椎 10°。',{hip,lumbar:16,thoracic:10},.1,'side'),
  option('farRound','离身＋弯腰','起拉杠距 14 cm，腰椎额外屈曲 16°、胸椎 10°。',{distance:14,lumbar:16,thoracic:10},.1,'side'),
  option('lowFar','低臀＋离身','髋高 '+low+' cm，起拉杠距增至 14 cm。',{hip:low,distance:14},.1,'side'),
  option('outWide','宽站外八','站距 '+stance+' cm，脚尖外展 '+toe+'°。',{stance,toe},.1,'front'),
  option('wideIn','宽站＋内扣','站距 '+stance+' cm，双膝向内收。可对照同宽站距。',{stance,inward:12},.1,'front'),
  sumo?option('semi','窄相扑小外八','站距 62 cm，脚尖外展 30°，握距不变。',{stance:62,toe:30},.1,'front'):
  option('closeWide','窄站＋宽握','站距 24 cm，双手握距增至 70 cm。',{stance:24,grip:70},.1,'front')]]]
}
export const library={squat,bench,deadlift:pull(false),'sumo-deadlift':pull(true),
 'elbow-demo':[['动作幅度',[option('short','小幅屈肘','只屈肘 45°，比较前臂力臂。',{},.5),option('full','大幅屈肘','旋转至 120°，比较手部高度。',{angle:120},.5)]]]}
export const reference={squat:'高杠深蹲',bench:'卧推 · 76 cm',deadlift:'传统硬拉','sumo-deadlift':'相扑硬拉','elbow-demo':'屈肘 100°'}
export const cases=id=>[option('base',reference[id],'参考动作'),...library[id].flatMap(([,rows])=>rows)]
export const loadKg=id=>id==='elbow-demo'?5:100
export function parameters(m,scene){
 const p=m.makePreset(Object.hasOwn(m.presets,scene.id)?scene.id:m.initial)
 const {arm,left,right,...patch}=scene.patch
 if(arm)for(const k of ['l','r'])Object.assign(p[k],arm)
 if(left)Object.assign(p.l,left)
 if(right)Object.assign(p.r,right)
 return m.validate({version:m.version,parameters:Object.assign(p,patch)})
}
