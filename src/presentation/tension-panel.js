import {muscleSections} from '../core/muscle-groups.js'
import {makeChart} from './chart.js'
import {indexAt,read,pairedSeries} from './tension-series.js'

const numbers=new Intl.NumberFormat('en-US',{maximumFractionDigits:1})
const fixed=x=>x==null?'—':numbers.format(x)
// One instance per viewer. Only the source of the current and reference
// trajectories changes between the preset, custom and replay views.
export function mountTension({motion:m,jump,draw,memo={}}){
 const arm=m.id==='elbow-demo',expanded=new Set(memo.expanded)
 const host=document.createElement('section')
 const button=(i,label)=>'<button data-value="'+i+'">'+label+'</button>'
 host.className='mlTension'
 host.innerHTML=`
    <div class="ezHeading"><h2>肌肉张力 <small>N</small></h2><div class="ezSide ezSegment" role="group" aria-label="身体侧别" ${arm?'hidden':''}>${button(0,'左侧')}${button(1,'右侧')}</div></div>
    <div class="tensionContext"></div>
    <div class="tensionTools"></div>
    <div class="ezSummary"><span></span><button class="ezMore"></button></div>
    <div class="ezTable" role="table" aria-label="肌群张力对照，单位牛顿">
     <div class="ezLine ezLabels" role="row">${['肌群','参考','当前','变化'].map(x=>'<span role="columnheader">'+x+'</span>').join('')}</div>
     <div class="ezRows" role="presentation"></div>
    </div>
`
 const $=selector=>host.querySelector(selector)
 const graph=document.querySelector('#tensionTemplate').content.firstElementChild.cloneNode(true)
 const nodes={}
 for(const el of [graph,...graph.querySelectorAll('[id]')]){
  nodes['#'+el.id]=el
  el.classList.add(el.id)
  el.id='tension-'+el.id
 }
 graph.classList.add('tensionGraph')
 graph.hidden=true
 graph.setAttribute('aria-label','全程肌肉张力对比')
 document.querySelector('.timeline').before(graph)
 const fold=nodes['#foldGraph']
 fold.setAttribute('aria-controls',nodes['#graphBody'].id)
 const key=graph.querySelector('.seriesKey')
 key.innerHTML='<i></i><span></span><i></i><span></span>'
 nodes['#graphValue'].hidden=true
 const close=document.createElement('button')
 close.textContent='×'
 close.setAttribute('aria-label','关闭肌肉张力曲线')
 graph.querySelector('.graphTitle').append(close)
 let side=memo.side??0,selected=-1,rows=[],groups=[],current,reference,revision=0
 let onSelect,onSide
 const plot=makeChart(k=>nodes[k],jump,{
  unit:()=>'N',signatureFor:()=>revision,
  seriesTitle:()=> (side?'右':'左')+' · '+groups[selected][0],
  paired:j=>pairedSeries(current,reference,j)
 })
 fold.onclick=()=>{plot.expand(nodes['#graphBody'].hidden);draw()}
 close.onclick=()=>{highlight(-1);draw()}
 function setSide(value){
  side=value
  for(const b of $('.ezSide').children)b.setAttribute('aria-pressed',+b.dataset.value===side)
 }
 setSide(side)
 $('.ezSide').onclick=e=>{
  const b=e.target.closest('button')
  if(!b)return
  setSide(+b.dataset.value)
  onSide?.(side)
  draw()
 }
 function highlight(index){
  selected=index
  onSelect?.(groups[index]?.[1]??[])
  graph.hidden=index<0
  for(const {i,r} of rows)r.querySelector('button').setAttribute('aria-pressed',i===selected)
 }
 function table(){
  const sections=muscleSections(m,groups)
  const host=$('.ezRows')
  host.replaceChildren()
  rows=[]
  let major=0
  const extra=sections.filter(g=>g.other.length)
  const open=extra.every(g=>expanded.has(g.id))
  $('.ezMore').hidden=!extra.length
  $('.ezMore').textContent=open?'收起辅助肌群':'全部展开'
  $('.ezMore').onclick=()=>{
   for(const g of extra)open?expanded.delete(g.id):expanded.add(g.id)
   table();draw()
  }
  for(const g of sections){
   major+=g.major.length
   const more=expanded.has(g.id)
   const list=more?[...g.major,...g.other]:g.major
   const block=document.createElement('div')
   block.setAttribute('role','rowgroup')
   block.setAttribute('aria-label',g.label)
   block.className='ezRegion'
   const head=document.createElement('div')
   head.setAttribute('role','row')
   const cell=document.createElement('div')
   cell.setAttribute('role','rowheader')
   cell.setAttribute('aria-colspan','4')
   const title=document.createElement(g.other.length?'button':'div')
   title.className='ezRegionTitle'
   title.innerHTML='<strong>'+g.label+'</strong><span>'+list.length+' / '+(g.major.length+g.other.length)+'</span>'
   if(g.other.length){
    title.setAttribute('aria-expanded',more)
    title.setAttribute('aria-label',(more?'收起':'展开')+g.label+'的其他 '+g.other.length+' 组肌肉')
    title.onclick=()=>{
     if(more)expanded.delete(g.id);else expanded.add(g.id)
     table();draw()
     document.getElementById(title.id)?.focus({preventScroll:true})
    }
    title.id='ez-region-'+g.id
   }
   cell.append(title);head.append(cell);block.append(head)
   for(const i of list){
    const r=document.createElement('div')
    r.className='ezLine ezValue'
    r.dataset.major=g.major.includes(i)
    r.setAttribute('role','row')
    r.innerHTML='<span role="cell"><button></button></span><span role="cell"></span><b role="cell"></b><strong role="cell"></strong>'
    const b=r.querySelector('button')
    b.textContent=groups[i][0]
    b.title='查看全程张力曲线'
    b.setAttribute('aria-pressed',selected===i)
    r.onclick=()=>{highlight(selected===i?-1:i);plot.expand(true);draw()}
    block.append(r)
    rows.push({i,r})
   }
   host.append(block)
  }
  if(selected>=0&&!rows.some(r=>r.i===selected))highlight(-1)
  $('.ezSummary span').textContent=groups.length?'主要肌群 '+major+' 组 · 显示 '+rows.length+' / '+groups.length:''
 }
 function render(d,ref,t,activation){
  if(d!==current||ref!==reference){
   current=d;reference=ref;revision++
   const next=d?.groups??ref?.groups??groups
   if(JSON.stringify(next)!==JSON.stringify(groups)){
    groups=next
    table()
   }
  }
  const now=indexAt(d,t),base=indexAt(ref,t)
  for(const {i,r} of rows){
   const j=i+side*groups.length
   const a=read(ref,j,base),b=read(d,j,now),delta=a==null||b==null?null:b-a
   const act=activation?.[i]?.activation
   if(Number.isFinite(act)){
    if(!r.activation){
     r.activation=document.createElement('small')
     r.querySelector('button').append(r.activation)
    }
    r.activation.textContent='激活 '+Math.round(100*act)+'%'
   }else if(r.activation){
    r.activation.remove();r.activation=null
   }
   const v=delta==null?null:(Math.round(b*10)-Math.round(a*10))/10
   r.children[1].textContent=fixed(a)
   r.children[2].textContent=fixed(b)
   r.children[3].textContent=v==null?'—':v===0?'持平':(v>0?'+':'−')+fixed(Math.abs(v))
   r.dataset.sign=v>0?'up':v<0?'down':''
  }
  graph.hidden=selected<0||!d
  if(graph.hidden)return
  const j=selected+side*groups.length
  const a=read(d,j,now),b=read(ref,j,base)
  plot.update(j,null,null,t,null,a,b)
  const value=x=>x==null?'—':fixed(x)+' N'
  key.children[1].textContent='当前 '+value(a)
  key.children[3].textContent='参考 '+value(b)
  nodes['#graphPlot'].setAttribute('aria-valuetext',Math.round(t*100)+'% · 当前 '+value(a)+' · 参考 '+value(b))
 }
 return {host,render,setSide,tools:$('.tensionTools'),context:$('.tensionContext'),
  get side(){return side},get selected(){return selected},
  state:()=>({expanded:[...expanded],side}),
  attach(parent,select,swap){
   parent.prepend(host)
   onSelect=select;onSide=swap
   highlight(selected)
  },
  clear(){highlight(-1)},hide(){graph.hidden=true}
 }
}
