// [seconds from the decoded clip start, jaw opening, lip spread].
// Timed to the shipped cuts, including the closures before each /b/.
export const cues=[
  [[0,0,0],[.08,.12,.2],[.18,.55,.5],[.31,.96,.42],[.41,.64,.3],
    [.475,0,0],[.545,0,0],[.62,.78,.21],[.699,.3,.36],[.78,.55,1],
    [.855,.43,.91],[.94,.09,.15],[.985,0,0]],
  [[0,0,0],[.065,.21,.24],[.135,.92,.48],[.22,.35,.64],[.273,.14,.05],
    [.317,.23,0],[.391,.79,.47],[.46,.32,.56],[.52,0,0],[.565,0,0],
    [.645,.86,.55],[.709,.49,.62],[.76,0,0],[.792,0,0],[.87,.86,.66],
    [1,.95,.69],[1.13,.85,.8],[1.22,.76,.9],[1.29,.38,.5],[1.38,0,0]]
]

export function mouthAt(track,time){
  const i=track.findIndex(row=>row[0]>=time)
  if(i<=0)return [0,0]
  const [a,x,y]=track[i-1],[b,u,v]=track[i]
  const r=(time-a)/(b-a),w=r*r*(3-2*r)
  return [x+(u-x)*w,y+(v-y)*w]
}

// One audio context per page. Enabling audio is an explicit user gesture.
// A remount keeps the switch, but never carries audio to a different motion.
export function createCheers(clips,{context=()=>new AudioContext(),random=Math.random,
    request=fn=>requestAnimationFrame(fn),cancel=id=>cancelAnimationFrame(id)}={}){
  let ctx,decoded,enabled=false,active,generation=0
  function stop(){
    generation++
    if(!active)return
    const {node,frame,speak}=active
    active=null
    cancel(frame)
    node.onended=null
    node.stop()
    node.disconnect()
    speak(0,0)
  }
  async function enable(value){
    enabled=value
    if(!value){stop();return}
    try{
      ctx??=context()
      const unlocked=ctx.resume()
      decoded??=Promise.all(clips.map(bytes=>
        ctx.decodeAudioData(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length))
      )).catch(error=>{decoded=null;throw error})
      await Promise.all([unlocked,decoded])
    }catch(error){
      enabled=false
      stop()
      throw error
    }
  }
  async function complete(speak){
    if(!enabled)return
    stop()
    const token=generation,index=Math.floor(random()*clips.length)
    const buffers=await decoded
    if(!enabled||generation!==token||ctx.state!=='running')return
    const node=ctx.createBufferSource()
    node.buffer=buffers[index]
    node.connect(ctx.destination)
    const start=ctx.currentTime
    const event=active={speak,node}
    function animate(){
      if(event!==active)return
      const elapsed=ctx.currentTime-start
      speak(...mouthAt(cues[index],elapsed))
      event.frame=request(animate)
    }
    node.onended=()=>{
      if(event!==active)return
      active=null
      node.disconnect()
      cancel(event.frame)
      speak(0,0)
    }
    node.start(start)
    animate()
  }
  return {enable,complete,stop,get enabled(){return enabled}}
}
