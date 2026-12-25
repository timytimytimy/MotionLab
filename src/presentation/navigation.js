// The same registry powers direct links, navigation and history.
export const paths={
 bench:'M3 20h17M6 20v4m11-4v4M3 15h2m4 0h8l5 4v5M10 15l3-7M6 7h15M8 4v6m11-6v6M7 15a1.7 1.7 0 1 1-3.4 0 1.7 1.7 0 0 1 3.4 0',
 squat:'M16 5a2.1 2.1 0 1 1-4.2 0A2.1 2.1 0 0 1 16 5ZM3 9h20M5 6v6m16-6v6M13 10l-5 7 11-1-3 8h5M9 10l5 3 4-4M9 17l-3 6h4',
 pull:'M18 5a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM15 9l-8 5 5 3-2 7h5M15 9l2 10M5 19h19M7 16v6m15-6v6',
 sumo:'M15.5 4a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM10 18V8h7v10M13.5 9v5M13 14l-7 2-1 8H2m12-10 7 2 1 8h3M2 19h23M3 16v6m21-6v6',
 arm:'M4 20l5-12h5l1 4-4 1-1 5c4-5 8-4 11-1l2-3m0 7c-5 5-15 3-19-1',
 other:'M4 5h7v7H4zm11 0h7v7h-7zM4 16h7v7H4zm11 0h7v7h-7z'
}
export function navigation(packages,current,signal){
 const menu=document.querySelector('#motionMenu')
 if(!menu)return
 menu.hidden=true
 const nav=document.createElement('nav')
 nav.id='motionRail'
 nav.setAttribute('aria-label','动作包')
 const toggle=document.createElement('button')
 toggle.id='motionSwitch'
 toggle.setAttribute('aria-controls',nav.id)
 toggle.setAttribute('aria-label','切换动作包')
 toggle.innerHTML='<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="3" width="16" height="14" rx="2"/><path d="M8 3v14"/></svg>'
 toggle.append(current.name)
 menu.before(toggle)
 const label=document.createElement('div')
 label.textContent='动作包'
 nav.append(label)
 const sorted=[...packages].sort((a,b)=>(a.motion.navigation?.order??50)-(b.motion.navigation?.order??50))
 for(const {motion:m,thumbnail} of sorted){
   const link=document.createElement('a')
   link.href='#motion='+m.id
   if(m===current)link.setAttribute('aria-current','page')
   if(thumbnail){
     const image=document.createElement('img')
     image.src=thumbnail
     image.alt=''
     image.width=336
     image.height=240
     image.draggable=false
     link.append(image)
   }else{
     // New packages can still be opened before their first render.
     link.innerHTML='<svg viewBox="0 0 27 27" width="31" height="31" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="'+(paths[m.navigation?.icon]??paths.other)+'"/></svg>'
   }
   link.append(m.name)
   link.onclick=()=>drawer(false)
   nav.append(link)
 }
 const shade=document.createElement('div')
 shade.id='railShade'
 shade.onclick=()=>drawer(false)
 document.querySelector('main').prepend(nav,shade)
 const compact=matchMedia('(max-width: 1000px)')
 function drawer(show){
  const on=compact.matches?show:!show
  nav.hidden=compact.matches?!show:show
  shade.hidden=!compact.matches||!show
  toggle.setAttribute('aria-expanded',String(on))
 }
 drawer(false)
 compact.addEventListener('change',()=>drawer(false),{signal})
 toggle.onclick=()=>drawer(compact.matches?nav.hidden:!nav.hidden)
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&compact.matches)drawer(false)},{signal})
}
