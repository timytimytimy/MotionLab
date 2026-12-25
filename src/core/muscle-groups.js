// A row in the dynamic results may span several meshes. Match the entire
// row once, preserving its original index for the two sides and reference.
const regions=[
 ['hips','髋部与臀部','gluteus_maximus gluteus_medius gluteus_minimus iliacus piriformis tensor_fasciae_latae'],
 ['thigh','大腿与膝','rectus_femoris biceps_femoris_long adductor_magnus adductor_longus gracilis sartorius'],
 ['trunk','躯干与核心','erector_spinae transversus_abdominis rectus_abdominis internal_oblique external_oblique quadratus_lumborum deep_spinal_muscles 肋间肌群 颈胸深层肌群'],
 ['calf','小腿与踝','gastrocnemius_medial soleus tibialis_anterior tibialis_posterior fibularis_longus extensor_digitorum_longus flexor_digitorum_longus'],
 ['chest','胸部','pectoralis_major_sternocostal pectoralis_major_clavicular'],
 ['shoulder','肩部与肩袖','deltoid_anterior deltoid_lateral deltoid_posterior coracobrachialis subscapularis supraspinatus infraspinatus teres_minor'],
 ['arm','上臂与肘','triceps_lateral triceps_long biceps_brachii_long biceps_brachii_short brachialis brachioradialis'],
 ['back','背部与肩胛','latissimus_dorsi trapezius serratus_anterior teres_major'],
 ['wrist','前臂与腕','flexor_carpi_radialis extensor_carpi_radialis_longus']
]
const byMuscle=new Map()
for(const [id,label,keys] of regions)for(const k of keys.split(' '))byMuscle.set(k,{id,label})

export function muscleSections(motion,groups){
 const order=new Map((motion.majorMuscles??[]).map((id,i)=>[id,i]))
 const sections=new Map()
 groups.forEach(([name,meshes],index)=>{
  const ids=[...(meshes??[]),name]
  const {id,label}=ids.map(k=>byMuscle.get(k)).find(Boolean)??{id:'other',label:'其他肌群'}
  if(!sections.has(id))sections.set(id,{id,label,major:[],other:[],rank:Infinity})
  const group=sections.get(id)
  const rank=Math.min(...ids.map(k=>order.get(k)??Infinity))
  group.rank=Math.min(group.rank,rank)
  if(Number.isFinite(rank))group.major.push({index,rank})
  else group.other.push(index)
 })
 return [...sections.values()].sort((a,b)=>a.rank-b.rank).map(({major,...g})=>({
  ...g,major:major.sort((a,b)=>a.rank-b.rank).map(r=>r.index)
 }))
}
