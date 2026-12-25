export function chartPaths(a,b,zoom=false,positions){
  const values=[...a,...b].filter(Number.isFinite)
  if(!zoom||!values.length)values.push(0)
  const low=Math.min(...values),peak=Math.max(...values)-low
  const step=peak>200?50:peak>40?5:peak>12?2:peak>3?.5:.1
  const bottom=Math.floor(low/step)*step
  const top=bottom+Math.max(step*4,Math.ceil((peak+low-bottom)/(4*step))*4*step)
  const x=i=>positions?1000*positions[i]:1000*i/(a.length-1),y=v=>+(100-100*(v-bottom)/(top-bottom)).toFixed(3)
  function path(data){
    return data.map((v,i)=>v==null?'':(data[i-1]==null?'M':'L')+x(i)+' '+y(v)).join('')
  }
  const areas=['','']
  for(let i=1;i<a.length;i++){
    const u=a[i-1],v=b[i-1],w=a[i],z=b[i]
    if([u,v,w,z].some(n=>n==null))continue
    const polygon=(j,x1,m,n,x2,p,q)=>{areas[j]+='M'+x1+' '+y(m)+'L'+x2+' '+y(p)+'V'+y(q)+'L'+x1+' '+y(n)+'Z'}
    if((u-v)*(w-z)<0){
      const t=(u-v)/(u-v-w+z),cross=x(i-1)+t*(x(i)-x(i-1)),h=u+t*(w-u)
      polygon(+(u<v),x(i-1),u,v,cross,h,h)
      polygon(+(w<z),cross,h,h,x(i),w,z)
    }else polygon(+(u+w<v+z),x(i-1),u,v,x(i),w,z)
  }
  return {top,bottom,live:path(a),base:path(b),areas}
}
export function makeChart($,jump,{unit,trajectory,paired,seriesTitle,signatureFor,zoom=()=>false,digits=k=>unit(k)==='N'?1:2}){
  const plot=$('#graphPlot'),cursor=$('#graphCursor'),fold=$('#foldGraph'),body=$('#graphBody')
  let position=0,signature='',ceiling=1,floor=0
  function scrub(e){
    const r=plot.getBoundingClientRect()
    jump((e.clientX-r.left)/r.width)
  }
  plot.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0)return
    plot.setPointerCapture(e.pointerId)
    scrub(e)
  }
  plot.onpointermove=e=>{if(plot.hasPointerCapture(e.pointerId))scrub(e)}
  plot.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return
    e.preventDefault()
    e.stopPropagation()
    jump(e.key==='Home'?0:e.key==='End'?1:position+(e.key==='ArrowLeft'?-.005:.005))
  }
  function expand(on){
    fold.setAttribute('aria-expanded',String(on))
    body.hidden=!on
  }
  return {expand,update(key,p,ref,t,opts,a,b){
    if(!Number.isFinite(a))a=null
    if(!Number.isFinite(b))b=null
    position=t
    const u=unit(key),fmt=n=>!Number.isFinite(n)?'—':n.toFixed(digits(key))+(u==='°'?'':' ')+u
    $('#graphName').textContent=seriesTitle(key)
    $('#graphValue').textContent=fmt(a)
    if(body.hidden)return
    const id=JSON.stringify([p,ref,key,signatureFor(opts)])
    if(signature!==id){
      signature=id
      const pair=paired?.(key,opts)
      const c=pair?chartPaths(pair.live,pair.base,zoom(),pair.positions):
        chartPaths(trajectory(p,key,opts),trajectory(ref,key,opts),zoom())
      ceiling=c.top
      floor=c.bottom
      $('#graphAxis').innerHTML=[4,3,2,1,0].map(i=>'<span>'+Number((floor+i*(ceiling-floor)/4).toFixed(1))+'</span>').join('')
      for(const [name,path] of Object.entries({liveCurve:c.live,baseCurve:c.base,riseArea:c.areas[0],fallArea:c.areas[1]}))$('#'+name).setAttribute('d',path)
    }
    plot.setAttribute('aria-valuenow',(t*100).toFixed(1))
    cursor.style.left=(100*t)+'%'
    cursor.classList.toggle('flip',t>.78)
    const [dot,base,tag]=cursor.children
    dot.hidden=tag.hidden=a==null
    base.hidden=b==null
    if(a!=null){
      dot.style.top=(100-100*(a-floor)/(ceiling-floor))+'%'
      tag.style.top=Math.max(0,Math.min(68,100-100*(a-floor)/(ceiling-floor)-29))+'%'
      tag.textContent=fmt(a)
    }
    if(b!=null)base.style.top=(100-100*(b-floor)/(ceiling-floor))+'%'
  }}
}
