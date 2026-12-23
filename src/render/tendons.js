// Visual attachment profiles for human-muscle-rig. Distances are millimetres
// in this asset's bind pose, not measured tendon lengths or force estimates.
function rise(a,b,x){
  const t=Math.max(0,Math.min(1,(x-a)/(b-a)))
  return t*t*(3-2*t)
}
const fall=(a,b,x)=>1-rise(a,b,x)
const {max,abs}=Math
const profiles=new Map()
function profile(names,fn){
  for(const name of names.split(' '))profiles.set(name,fn)
}
const tips=(a,b,gain=1)=>({from,to})=>gain*max(fall(.32*a,a,from),fall(.32*b,b,to))
const distal=(a,b,origin)=>({y,from})=>max(fall(a,b,y),fall(.28*origin,origin,from))

// Shared superficial distal sheet, shorter deep junction. Preserve three bellies.
profile('triceps_long',({from,to})=>max(fall(11,46,from),fall(29,85,to)))
profile('triceps_lateral',({from,to})=>max(fall(5,25,from),fall(27,78,to)))
profile('triceps_medial',tips(19,32))
profile('anconeus',tips(15,12,.78))
profile('biceps_brachii_long',({y})=>max(rise(1226,1266,y),fall(1046,1110,y)))
profile('biceps_brachii_short',({y})=>max(rise(1278,1312,y),fall(1070,1108,y)))
profile('brachialis',distal(1012,1052,24))
profile('coracobrachialis',tips(27,25))
profile('brachioradialis',distal(850,933,27))
profile('pronator_teres supinator',tips(22,21))
profile('pronator_quadratus',tips(10,10,.66))
// Cross the wrist without cutting back to muscle colour at the fingers.
profile('palmaris_longus flexor_carpi_radialis extensor_carpi_radialis_longus',distal(884,951,26))
profile('flexor_carpi_ulnaris extensor_carpi_ulnaris extensor_carpi_radialis_brevis',distal(853,917,22))
profile('flexor_digitorum_superficialis extensor_digitorum',distal(863,944,25))
profile('flexor_digitorum_profundus flexor_pollicis_longus thumb_extensors',distal(839,903,19))
profile('thenar_muscles adductor_pollicis hypothenar_muscles',tips(10,14,.8))
profile('interossei_hand lumbricals_hand',({y})=>.78*fall(722,743,y))

// The broad sternal edge is not represented by the single origin landmark.
const pec=({from,to})=>max(fall(27,68,to),.82*fall(7,26,from))
profile('pectoralis_major_clavicular pectoralis_major_abdominal',pec)
profile('pectoralis_major_sternocostal',p=>max(pec(p),
  fall(2.8,15,p.edge)*rise(1170,1206,p.y)*fall(1295,1318,p.y)))
profile('pectoralis_minor',({to,z})=>max(fall(7,26,to),.73*rise(146,166,z)))
profile('deltoid_anterior deltoid_lateral deltoid_posterior',tips(21,43))
profile('supraspinatus infraspinatus teres_minor subscapularis',tips(15,41))
profile('teres_major',tips(20,37))
profile('serratus_anterior serratus_posterior_inferior',tips(23,26,.64))
profile('latissimus_dorsi',({x,y,to})=>max(fall(14,50,to),.86*fall(16,68,x)*fall(1030,1150,y)))
profile('trapezius_upper trapezius_middle trapezius_lower',({x,to})=>max(.84*fall(6,23,x),fall(9,32,to)))
profile('rhomboids',({x,to})=>max(.69*fall(4,13,x),fall(6,22,to)))
profile('erector_spinae deep_spinal_muscles',distal(860,975,29))
profile('rectus_abdominis',({y})=>max(fall(818,869,y),.78*rise(1148,1191,y)))
profile('external_oblique internal_oblique transversus_abdominis',({x,z,from})=>
  max(.87*fall(44,81,x)*rise(115,166,z),.68*fall(10,31,from)))
profile('quadratus_lumborum intercostals',tips(23,25,.6))
profile('sternocleidomastoid levator_scapulae splenius semispinalis_capitis scalenes',tips(20,26,.84))
// Grouped structures with no individual attachment records: subtle edge only.
profile('infrahyoid_muscles',({y})=>.52*rise(1400,1425,y))
profile('pelvic_floor',({x})=>.5*rise(35,48,x))
profile('adductor_hallucis',({z})=>.57*rise(156,174,z))

profile('gluteus_maximus',({x,y,to})=>max(fall(20,71,to),.65*fall(6,25,x)*rise(816,905,y)))
profile('gluteus_medius gluteus_minimus',tips(23,43))
profile('tensor_fasciae_latae',distal(781,826,20))
profile('piriformis deep_hip_rotators pectineus',tips(15,27))
profile('iliacus psoas_major',tips(24,68))
profile('sartorius gracilis',distal(325,396,39))
profile('rectus_femoris',distal(410,501,68))
profile('vastus_lateralis vastus_medialis vastus_intermedius',({x,y,from})=>
  max(fall(389,451,y)*fall(21,54,abs(x-82)),.67*fall(12,39,from)))
profile('adductor_longus adductor_brevis adductor_magnus',tips(44,39))
profile('biceps_femoris_long',distal(373,455,78))
profile('biceps_femoris_short',distal(369,421,29))
profile('semitendinosus',distal(348,482,57))
profile('semimembranosus',distal(341,414,128))
profile('gastrocnemius_medial gastrocnemius_lateral',distal(139,202,42))
profile('soleus',distal(110,182,29))
profile('popliteus',tips(28,16))
profile('tibialis_anterior tibialis_posterior fibularis_longus',distal(58,149,30))
profile('extensor_digitorum_longus flexor_digitorum_longus',distal(49,127,25))
profile('extensor_hallucis_longus flexor_hallucis_longus fibularis_brevis',distal(24,96,16))
profile('abductor_hallucis little_toe_muscles flexor_hallucis_brevis extensor_hallucis_brevis',tips(15,25))
profile('interossei_foot flexor_digitorum_brevis',({z,from})=>max(.83*rise(149,182,z),fall(8,20,from)))

// Lower envelope of the medial border, allowing slight slope between rows.
function sternalBorder(points){
  const rows=new Map()
  for(const {x,y} of points){
    const row=Math.round(y)
    rows.set(row,Math.min(rows.get(row)??Infinity,x))
  }
  for(const p of points){
    let inner=p.x
    for(const [y,x] of rows)inner=Math.min(inner,x+.52*abs(p.y-y))
    p.edge=p.x-inner+p.fray*.49
  }
}

export function buildTendonMask(geometry,meta){
  const {position,palette}=geometry.attributes
  const mask=new Uint8Array(position.count)
  const joints=new Map(meta.joints.map(j=>[j.name,j.position]))
  const point=a=>a && a.offset.map((v,i)=>1000*(v+joints.get(a.joint)[i]))
  const ids=new Map(), cells=new Map()
  for(const s of meta.structures){
    if(s.layer!=='muscles'||!profiles.has(s.base))continue
    const entry={base:s.base,start:point(s.attachments?.[0]),end:point(s.attachments?.at(-1)),points:[]}
    ids.set(s.id,entry)
    cells.set(s.cell,entry)
  }
  for(const p of meta.patches)cells.set(p.cell,ids.get(p.covering))
  for(let i=0;i<position.count;i++){
    const entry=cells.get(Math.floor(palette.getX(i)*512))
    if(!entry)continue
    const X=1000*position.getX(i),x=abs(X),y=1000*position.getY(i),z=1000*position.getZ(i)
    const fray=2.6*Math.sin(x*.35+z*.17+y*.029)+1.6*Math.sin(z*.53-x*.19)
    const distance=v=>v?Math.hypot(X-v[0],y-v[1],z-v[2])+fray:Infinity
    entry.points.push({i,x,y:y+fray,z,fray,from:distance(entry.start),to:distance(entry.end)})
  }
  for(const {base,points} of ids.values()){
    if(base==='pectoralis_major_sternocostal')sternalBorder(points)
    const shade=profiles.get(base)
    for(const p of points)mask[p.i]=Math.round(255*shade(p))
  }
  return mask
}
