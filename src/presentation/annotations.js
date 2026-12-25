// Reusable joint / muscle callouts. Anchors are reprojected on zoom, pan
// and rotation even when the playback clock is paused.
export function mountAnnotations(notes){
  notes.innerHTML='<div><i></i><span><b></b></span></div>'.repeat(2)
  for(const item of notes.children)item.lastChild.prepend(document.createTextNode(''))
  notes.classList.add('motionNotes')
  notes.hidden=true
  return (marks,sides,project,w,h,anchor)=>{
    if(!marks.length||!anchor||w<340||h<225){notes.hidden=true;return}
    notes.hidden=false
    const clamp=(n,a,b)=>Math.max(a,Math.min(b,n))
    const levels=[]
    Array.from(notes.children).forEach((item,i)=>{
      item.hidden=true
      const m=marks[i]
      if(!m||w<470&&i===1)return
      const locate=side=>{
        for(const mesh of m.meshes??[m.mesh]){
          const point=anchor(mesh,side)
          if(point)return point
        }
      }
      const positions=m.joint?[project(m.joint)]:sides.map(locate).filter(Boolean).map(project).sort((a,b)=>a.x-b.x)
      if(!positions.length)return
      const point=i?positions.at(-1):positions[0]
      const {x,y}=point
      if(x<0||x>w||y<0||y>h+20)return
      const [line,tag]=item.children
      item.hidden=false
      tag.firstChild.textContent=m.name+' '
      const value=tag.lastChild
      value.className=m.ratio>0?'up':m.ratio<0?'down':''
      value.textContent=m.text
      const width=tag.offsetWidth
      const right=marks.length>1?i===1:x<w*.5
      const tx=clamp(x+(right?1:-1)*Math.min(w*.15,145)+(right?0:-width),16,w-width-16)
      let ty=clamp(y-h*.19,w<470?84:104,h-65)
      if(levels.some(v=>Math.abs(v.ty-ty)<38&&Math.abs(v.tx-tx)<width+10))ty+=42
      levels.push({tx,ty})
      tag.style.transform='translate('+tx+'px,'+(ty-16)+'px)'
      const dx=clamp(x,tx+6,tx+width-6)-x,dy=ty-y
      line.style.width=Math.hypot(dx,dy)+'px'
      line.style.transform='translate('+x+'px,'+y+'px) rotate('+Math.atan2(dy,dx)+'rad)'
    })
  }
}
