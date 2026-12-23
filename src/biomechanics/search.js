// Bounded integer grids. Use integer ticks for fractional units.
// evaluate receives a borrowed point and returns null or a standalone candidate.
// Each objective gives a lexicographically minimized score array, or null to reject.
function compare(a,b) {
  for (let i=0;i<a.length;i++) {
    const d=a[i]-b[i]
    if (Math.abs(d)>1e-8) return d
  }
  return 0
}

export function search({axes,evaluate,objectives,seeds=3,rounds=1},{mode='fast'}={}) {
  const keys=Object.keys(axes), goals=Object.keys(objectives)
  if (!['fast','full'].includes(mode) || !keys.length || !goals.length ||
      !Number.isSafeInteger(rounds) || rounds<1 || !Number.isSafeInteger(seeds) || seeds<1) throw Error('无效搜索设置')
  const grid={}, coarse={}
  for(const k of keys){
    const {min,max,step,fine=1}=axes[k]
    if(![min,max,step,fine].every(Number.isSafeInteger) || min>max || fine<1 ||
       step<fine || step%fine || (max-min)%fine) throw Error('无效搜索网格 '+k)
    grid[k]=Array.from({length:1+(max-min)/fine},(_,i)=>min+i*fine)
    coarse[k]=grid[k].filter(x=>(x-min)%step===0 || x===max)
  }
  const top={}, counts={}
  for (const g of goals) {top[g]=[]; counts[g]=0}
  const point=Object.fromEntries(keys.map(k=>[k,0]))
  const seen=mode==='fast'?new Set():null
  let total=0
  function visit(space,level=0) {
    if(level<keys.length){
      const k=keys[level]
      for(const x of space[k]) {
        point[k]=x
        visit(space,level+1)
      }
      return
    }
    if(seen){
      const key=keys.map(k=>point[k]).join(',')
      if(seen.has(key))return
      seen.add(key)
    }
    total++
    const candidate=evaluate(point)
    if(!candidate)return
    for(const g of goals){
      const score=objectives[g](candidate)
      if(score==null)continue
      const list=top[g]
      if(!Array.isArray(score)||!score.length||!score.every(Number.isFinite)||
         (list.length && list[0].score.length!==score.length)) throw Error('无效评分 '+g)
      counts[g]++
      const pos=list.findIndex(o=>compare(score,o.score)<0)
      const limit=seen?seeds:1
      if(pos<0 && list.length>=limit)continue
      list.splice(pos<0?list.length:pos,0,{point:{...point},candidate,score})
      if(list.length>limit)list.pop()
    }
  }
  visit(seen?coarse:grid)
  const coarseCount=seen?total:0
  const refined=new Set()
  for(let round=0;seen && round<rounds;round++){
    // Freeze centres before refining. A later hit must not move the search window.
    const centres=new Map()
    for (const {point:p} of Object.values(top).flat()) centres.set(JSON.stringify(p),p)
    for (const [key,p] of centres){
      if(refined.has(key))continue
      refined.add(key)
      const local={}
      for (const k of keys) local[k]=grid[k].filter(x=>Math.abs(x-p[k])<=axes[k].step)
      visit(local)
    }
  }
  const winners=Object.fromEntries(goals.map(g=>[g,top[g][0]?.candidate??null]))
  return {mode,grid,total,coarseCount,counts,winners}
}
