// Display policy only. The motion solver and sampled tensions are independent.
const chest=['pectoralis_major_clavicular','pectoralis_major_sternocostal','pectoralis_major_abdominal']
const shoulder=['deltoid_anterior','deltoid_lateral','deltoid_posterior']
const traps=['trapezius_upper','trapezius_middle','trapezius_lower']
const back=['latissimus_dorsi',...traps]
const arm=['triceps_lateral','triceps_long','biceps_brachii_long','biceps_brachii_short']
const hip=['gluteus_maximus','gluteus_medius','tensor_fasciae_latae']
const thigh=['rectus_femoris','vastus_lateralis','vastus_medialis','sartorius','gracilis','adductor_longus','biceps_femoris_long','semitendinosus']
const calf=['gastrocnemius_medial','gastrocnemius_lateral']
const all=[...chest,...shoulder,...back,...arm,...hip,...thigh,...calf,'external_oblique','rectus_abdominis']
const covers={
  vastus_intermedius:['rectus_femoris','vastus_lateralis','vastus_medialis'],
  semimembranosus:['semitendinosus','biceps_femoris_long','gracilis'],
  biceps_femoris_short:['biceps_femoris_long'],
  adductor_brevis:thigh,adductor_magnus:[...thigh,...hip],
  iliacus:[...thigh,'external_oblique','rectus_abdominis'],
  psoas_major:[...thigh,'external_oblique','rectus_abdominis'],
  gluteus_minimus:hip,piriformis:hip,soleus:calf,tibialis_posterior:calf,
  pectoralis_minor:[...chest,'deltoid_anterior'],
  serratus_anterior:[...chest,'latissimus_dorsi'],
  rhomboids:back, levator_scapulae:traps,
  supraspinatus:[...traps,...shoulder], infraspinatus:[...back,...shoulder],
  teres_minor:[...shoulder,'latissimus_dorsi'], teres_major:[...shoulder,'latissimus_dorsi'],
  subscapularis:[...chest,...shoulder,'latissimus_dorsi'],
  coracobrachialis:[...chest,...shoulder,...arm],
}
export function surfaceLayer(targets=[],manual=null){
  const selected=new Set(targets)
  const near=targets.flatMap(name=>covers[name]??[])
  const deep=manual===null && near.length>0
  const bases=new Set((deep?near:all).filter(name=>!selected.has(name)))
  const opacity=manual??(deep ? .32 : .5)
  return {bases,selected,opacity}
}
