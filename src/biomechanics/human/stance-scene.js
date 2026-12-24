// Coordinates in m, y up, z forward, bilateral flexion axes parallel to x.
const sub=(a,b)=>a.map((x,i)=>x-b[i])
const vec=a=>a.join(' ')
const inertia=(m,c,r)=>`<inertial pos="${vec(c)}" mass="${m}" diaginertia="${vec(r.map(x=>m*x*x))}"/>`
const pivot=(id,b)=>`<joint name="${id}" axis="1 0 0" damping="${b}"/>`
export function scene({body,bar,hip,H,K,A,toe,kg=100},dt=.001,tc=.01,support){
 const part=(i,at,r)=>inertia(body[i][0],sub(body[i][1],at),r)
 const limb=(s,i)=>{
  const mirror=a=>[s*a[0],a[1],a[2]]
  const h=mirror(H),k=mirror(K),a=mirror(A)
  const pads=[]
  for(const z of [-.065,.185])for(const x of [-.038,.038]){
   const c=Math.cos(toe),u=Math.sin(toe)
   pads.push(`<geom type="sphere" pos="${vec([s*(z*u+x*c),-a[1]+.016,z*c-x*u])}" size=".016"/>`)
  }
  return `<body name="thigh${i}" pos="${vec(sub(h,hip))}">${pivot('hip'+i,38)}${part(i+3,h,[.14,.06,.14])}
   <body name="shin${i}" pos="${vec(sub(k,h))}">${pivot('knee'+i,32)}${part(i+1,k,[.11,.039,.11])}
    <body name="patella${i}">${part(i+2,k,[.023,.023,.023])}</body>
    <body name="foot${i}" pos="${vec(sub(a,k))}">${pivot('ankle'+i,20)}${part(i,a,[.08,.08,.05])}${pads.join('')}</body>
   </body></body>`
 }
 return `<mujoco><compiler angle="radian"/><option gravity="0 -9.81 0" timestep="${dt}" integrator="implicitfast" cone="elliptic" impratio="8" ${support?'tolerance="0" ls_tolerance="1e-8" iterations="8" ls_iterations="45"':'tolerance="1e-11"'}/>
 <default><geom friction=".5 .005 .0001" solref="${tc} 1" solimp=".95 .99 .001"/></default>
 <worldbody><geom type="plane" quat=".7071067811865476 -.7071067811865476 0 0" size="0 0 .1"/>
 <body name="pelvis" pos="${vec(hip)}"><freejoint/>${part(0,hip,[.10,.12,.12])}
 <body name="torso">${pivot('lumbar',55)}${part(1,hip,[.19,.11,.19])}
 <body name="arms">${part(2,hip,[.18,.28,.28])}</body>
 ${support?.xml??`<body name="bar" pos="${vec(sub(bar,hip))}">${inertia(kg,[0,0,0],[.14,.80,.80])}</body>`}</body>
 ${limb(1,3)}${limb(-1,7)}
 </body></worldbody>${support?.contact??''}</mujoco>`
}
