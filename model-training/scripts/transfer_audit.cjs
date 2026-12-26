'use strict'
// Independent vertical-load audit of archived development trials. SI except ms and mm.
// No simulator imports, contact synthesis or classification of training success.
function check(ok, label) {
  if (!ok) throw new Error(label)
}

function near(a, b, tol, label) {
  check(Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= tol, label)
}

// Only the unquoted, comma-separated numeric receipts emitted by these probes.
function read(text) {
  check(typeof text === 'string' && !text.includes('"'), 'format')
  const [header, ...lines] = text.trimEnd().split(/\r?\n/)
  const keys = header.split(',')
  check(new Set(keys).size === keys.length && lines.length, 'header')
  return lines.map(line => {
    const cells = line.split(',')
    check(cells.length === keys.length, 'columns')
    return Object.fromEntries(keys.map((k, i) => [k, cells[i]]))
  })
}

function num(r, k) {
  const s = r[k]
  check(typeof s === 'string' && /^-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(s)
    && Number.isFinite(+s), 'invalid ' + k)
  return +s
}

function matrix(rows, fields, sets) {
  const codes = new Set()
  for (const r of rows) {
    const key = JSON.stringify(fields.map(k => r[k]))
    check(!codes.has(key) && fields.every((k, i) => sets[i].includes(r[k])), 'identity')
    codes.add(key)
  }
  check(rows.length === sets.reduce((n, xs) => n * xs.length, 1), 'coverage')
}

// Only a transition witness. A held bar, an upward force or a rising COM
// alone cannot supply the missing preceding support phase.
function witness(rows) {
  let loaded = false, first = null, run = 0, best = 0, gap = 0, aboveOnSupport = 0
  for (const x of rows) {
    const contact = x.l !== 0 || x.r !== 0 || x.nl > 0 || x.nr > 0
    if (x.remote > 0 || x.other > 0) loaded = false
    if (x.l > 0 && x.r > 0 && x.before <= 0 && x.remote === 0 && !x.other) loaded = true
    if (contact && x.force > x.weight) aboveOnSupport++
    if (loaded && !contact && x.before > 0 && x.after > 0 &&
        x.left > 0 && x.right > 0 && x.back === 0 && x.remote === 0 && !x.other) {
      if (first === null) first = x.start
      best = Math.max(best, ++run)
      gap = Math.max(gap, x.after)
    } else run = 0
  }
  return {loaded, first, best, gap, aboveOnSupport}
}

function replay(r, raw) {
  const dt = num(r, 'dt_ms'), kg = num(r, 'kg'), weight = kg * 9.81
  const blocks = ['conventional', 'sumo'].includes(r.variant)
  check(kg === 20 && dt === 0.125 && raw.length > 1 && r.axes, 'trial')
  const steps = []
  for (const [i, x] of raw.entries()) {
    const end = (i + 1) * dt
    near(num(x, 'ms'), end, 0, 'clock')
    check(x.axes === (i === raw.length - 1 ? r.axes : ''), 'terminal')
    const left = num(x, 'left'), right = num(x, 'right'), back = num(x, 'back')
    const force = left + right + back
    const l = num(x, 'block_l'), rr = num(x, 'block_r')
    const remote = num(x, 'remote_mm')
    near(force, num(x, 'human_on_bar'), 2e-6, 'force partition')
    check(remote === 0 && num(x, 'error_Ns') >= 0 && num(x, 'error_Ns') <= 1e-8, 'reaction')
    let before = null, after = null
    if (blocks) {
      before = num(x, 'start_gap_mm')
      after = num(x, 'end_gap_mm')
      if (i) near(before, steps[i - 1].after, 1e-9, 'gap continuity')
    } else {
      check(l === 0 && rr === 0 && x.start_gap_mm === '' && x.end_gap_mm === '', 'unexpected rack')
    }
    if (!x.axes) steps.push({start: i * dt, l, r: rr, before, after, left, right, back,
      force, weight, remote})
  }
  near(num(r, 'stop_ms'), raw.length * dt, 0, 'stop')
  near(num(r, 'valid_ms'), steps.length * dt, 0, 'valid')
  let v = 0, z = 0, human = 0, rack = 0, gravity = 0
  let peak = -Infinity
  for (const x of steps) {
    const h = dt / 1000
    human += x.force * h
    rack += (x.l + x.r) * h
    gravity += weight * h
    v += (x.force + x.l + x.r - weight) * h / kg
    z += v * dt
    peak = Math.max(peak, x.force)
  }
  near(v * kg, human + rack - gravity, 1e-10, 'impulse')
  near(peak, num(r, 'peak_human_N'), 2e-6, 'peak')
  const delta = z - num(r, 'last_height_delta_mm')
  near(delta, 0, 1e-7, 'vertical displacement')
  const w = blocks ? witness(steps) : null
  if (blocks) {
    check(w.loaded, 'no bilateral start')
    near(w.best * dt, num(r, 'bilateral_clear_ms'), 0, 'release')
    if (w.best) near(w.gap, num(r, 'peak_gap_mm'), 1e-9, 'gap peak')
    else check(r.peak_gap_mm === '', 'false clearance')
  }
  return {variant:r.variant, mass_kg:kg, demand_kg:num(r, 'plan_kg'), valid_steps:steps.length,
    hand_body_Ns:human, support_Ns:rack, gravity_Ns:gravity, velocity_m_s:v,
    height_mm:z, height_error_mm:delta, over_weight_supported_ms:w ? w.aboveOnSupport*dt : null,
    clear_from_ms:w?.first ?? null, longest_clear_ms:w ? w.best * dt : null,
    evidence:!blocks ? 'no_rack' : w.best ? 'transient_clearance' : 'supported'}
}

function contactBudget(rows, tag) {
  const sides = ['l', 'r']
  const totals = []
  for (const side of sides) {
    const patches = rows.filter(x => x.variant === tag && x.side === side)
    const names = new Set()
    let up = 0, down = 0, normal = 0, tangent = 0, capacity = 0, thumb = 0, index = 0
    for (const x of patches) {
      check(!names.has(x.body) && x.body.endsWith('_' + side), 'patch identity')
      names.add(x.body)
      const f = num(x,'vertical_N'), n = num(x,'normal_N'), t = num(x,'tangent_N'), mu = num(x,'mu')
      check(n >= 0 && t >= 0 && mu === 1 && t <= n * mu + 1e-6 &&
        Math.abs(f) <= Math.hypot(n,t) + 1e-6, 'contact feasibility')
      up += Math.max(0, f)
      down += Math.max(0, -f)
      normal += n
      tangent += t
      capacity += mu*n
      if (x.body === 'distal_thumb_' + side) thumb += n
      if (x.body === '2proxph_' + side) index += f
    }
    check(patches.length === (side === 'l' ? 10 : 9) &&
      ['2proxph','distal_thumb','firstmc','fifthmc','2distph','3distph','4distph','5distph']
        .every(n => names.has(n + '_' + side)), 'patch coverage')
    totals.push({variant:tag,side,up_N:up,down_N:down,net_N:up-down,
      normal_sum_N:normal,tangent_sum_N:tangent,friction_fraction:tangent/capacity,
      distal_thumb_normal_N:thumb,index_prox_vertical_N:index})
  }
  near(totals[0].net_N + totals[1].net_N, 196.2, 2e-6, 'static balance')
  return totals
}

// From rest with no rack: z_n = h²/m * sum_i (n-i+1)(F_i - mg).
// This weighted mean is known even when individual physics steps were not archived.
// It is not a time average. No interpolation of the sparse joint samples.
function benchBudget(r, family) {
  const h = num(r,'dt_ms')/1000, m = num(r,'kg'), T = num(r,'valid_ms')/1000
  const n = Math.round(T/h), weight = m*9.81, peak = num(r,'peak_human_N')
  check(n > 0 && m === num(r,'plan_kg') && T <= 0.05, 'window')
  near(n*h,T,1e-12,'step alignment')
  near(num(r,'stop_ms'),1000*(T + (r.axes ? h : 0)),1e-8,'failure time')
  if (!r.axes) near(T,0.05,1e-12,'short trial')
  near(peak/weight*100,num(r,'peak_percent'),1e-5,'fraction')
  const dz = num(r,'last_height_delta_mm')
  const effective = weight + 2*m*dz/1000/(T*(T+h))
  check(effective <= peak+2e-5, 'impossible displacement')
  return {family,variant:r.variant,kg:m,dt_ms:h*1000,omit:r.omit_plan ?? null,
    valid_ms:T*1000,peak_N:peak,weighted_N:effective,deficit_N:weight-effective,
    height_mm:dz,terminal:r.axes || 'window_end'}
}

function audit(inputs) {
  const src = Object.fromEntries(Object.entries(inputs).map(([k,v]) => [k,read(v)]))
  const {refine,refine_steps:steps,contacts,rollouts,mcp,moments,approach} = src
  const dead = ['conventional','sumo'], idx = ['index0','index-10']
  const codes = new Set(['bench_blades/20','bilateral_palm/20',
    ...dead.flatMap(x=>[x+'/20',x+'/40'])])
  const route = x => x.variant+'/'+x.plan_kg
  check(steps.length === 678 && steps.every(x=>codes.has(route(x)) &&
    x.kg === '20' && x.dt_ms === '0.125'), 'sample identity')
  const impulse = refine.map(x=>{
    check(codes.delete(route(x)), 'trial identity')
    return replay(x,steps.filter(t=>route(t) === route(x)))
  })
  check(!codes.size && contacts.length === 38, 'incomplete evidence')
  const budgets = idx.flatMap(tag=>contactBudget(contacts,tag))
  const dt = ['0.125','0.25']
  matrix(rollouts,['variant','kg','dt_ms'],[[...idx,'wrist0','wrist-10'],['5','20'],[...dt,'0.5']])
  matrix(approach,['variant','kg','dt_ms'],[idx.map(v=>'approach_'+v),['20'],dt])
  matrix(mcp,['variant','kg','dt_ms','omit_plan'],[idx,['20'],dt,['0','1']])
  const matches = (a,b)=>a.variant===b.variant && a.dt_ms===b.dt_ms && a.omit_plan===b.omit_plan
  check(moments.length===260 && moments.every(x=>mcp.some(r=>matches(r,x))), 'joint coverage')
  const onset = mcp.map(r=>{
    const pts=moments.filter(x=>matches(r,x))
    const first=pts[0]
    check(pts.length===1+Math.floor(num(r,'valid_ms')), 'samples')
    for (const [i,x] of pts.entries()) {
      near(num(x,'before_ms'),i ? i-num(r,'dt_ms') : 0,1e-9,'joint clock')
      near(num(x,'muscle_Nm')+num(x,'constraint_Nm')+num(x,'other_Nm'),
        num(x,'inertial_Nm'),1e-6,'joint dynamics')
      check(num(x,'human_on_bar_N')<=num(r,'peak_human_N')+1e-6, 'sample peak')
    }
    const target=num(r,'target_constraint_Nm'), actual=num(first,'constraint_Nm')
    near(num(first,'muscle_Nm')+num(first,'other_Nm')+target,0,1e-6,'static torque')
    if (r.omit_plan==='0') {
      const ref=rollouts.find(x=>x.kg==='20' && x.variant===r.variant && x.dt_ms===r.dt_ms)
      for (const k of ['axes','valid_ms','peak_human_N','last_height_delta_mm'])
        check(r[k]===ref[k],'control changed')
    }
    return {variant:r.variant,dt_ms:+r.dt_ms,omit:+r.omit_plan,
      static_Nm:target,initial_Nm:actual,initial_gap_Nm:actual-target,
      right_proximal_N:num(first,'proximal_N'),terminal:r.axes}
  })
  const bench = [...rollouts.map(r=>benchBudget(r,'base')),
    ...mcp.filter(r=>r.omit_plan==='1').map(r=>benchBudget(r,'inverse_ablation')),
    ...approach.map(r=>benchBudget(r,'approach'))]
  return {impulse,budgets,onset,bench}
}

// Private paired.csv: in addition to the signed vertical loads, check
// nonnegative per-support normal loads. Never infer release from cancellation.
function paired(text, control) {
  const groups = new Map()
  for (const r of read(text)) {
    const id = [r.variant,r.omit_plan,r.dt_ms,r.rack].join('/')
    if (!groups.has(id)) groups.set(id,[])
    groups.get(id).push(r)
  }
  const keys = ['variant','omit_plan','dt_ms','rack']
  matrix([...groups.values()].map(rows=>rows[0]), keys,
    [['index0','index-10'],['0','1'],['0.125','0.25'],['0','1']])
  return [...groups.values()].map(rows=>{
    const r = rows[0], rack = r.rack === '1', dt = num(r,'dt_ms')
    const valid = []
    let v = 0, z = 0, previous = null, area = 0, hands = 0, maxForce = -Infinity
    for (const [i,x] of rows.entries()) {
      check(x.kg === '20' && typeof x.axes === 'string' &&
        (!x.axes || i === rows.length-1),'terminal')
      near(num(x,'ms'),(i+1)*dt,0,'rack clock')
      check(num(x,'ms') <= 50 && num(x,'fit_Nm') >= 0 && num(x,'fit_Nm') <= 1e-6 &&
        num(x,'error_Ns') >= 0 && num(x,'error_Ns') <= 1e-8, 'rack residual')
      const left = num(x,'left'), right = num(x,'right'), back = num(x,'back')
      const force = left+right+back, l = num(x,'block_l'), rr = num(x,'block_r')
      const nl = num(x,'support_l_N'), nr = num(x,'support_r_N')
      const hl = num(x,'hand_l_N'), hr = num(x,'hand_r_N')
      const remote = num(x,'remote_mm'), other = num(x,'other_normal_N')
      check(Math.min(nl,nr,hl,hr,remote,other)>=0, 'negative norm')
      check((nl>0 || l===0) && (nr>0 || rr===0) &&
        (hl>0 || left===0) && (hr>0 || right===0),'force without normal')
      near(force,num(x,'human_on_bar'),2e-6,'rack partition')
      let before=null, after=null
      if (rack) {
        before=num(x,'before_mm')
        after=num(x,'after_mm')
        near(before,previous ?? 0,1e-7,'rack gap')
        previous=after
      } else {
        check(!nl && !nr && !l && !rr && x.before_mm==='' && x.after_mm==='','control rack')
      }
      v += dt/1000*(force+l+rr-196.2)/20
      z += dt*v
      near(v,num(x,'vz_m_s'),1e-6,'bar speed')
      near(z,num(x,'bar_mm'),1e-5,'bar displacement')
      if (x.axes) continue
      const start=i*dt
      valid.push({start,before,after,l,r:rr,left,right,back,force,weight:196.2,
        remote, nl,nr,hl,hr,other,v,z})
      area += (l+rr)*dt/1000
      hands += (left+right)*dt/1000
      maxForce=Math.max(force,maxForce)
    }
    const last=rows[rows.length-1], t=valid[valid.length-1]
    check(t && (last.axes || num(last,'ms')===50),'truncation')
    if (!rack) {
      const ref=control.find(x=>keys.slice(0,3).every(k=>r[k]===x[k]))
      check(ref && ref.axes===last.axes,'control identity')
      near(num(ref,'valid_ms'),valid.length*dt,0,'control duration')
      near(num(ref,'peak_human_N'),maxForce,2e-4,'control peak')
      near(num(ref,'last_height_delta_mm'),t.z,1e-5,'control height')
    }
    const w=rack ? witness(valid) : null
    return {variant:r.variant,omit:r.omit_plan,dt_ms:dt,rack,valid_ms:valid.length*dt,
      support_Ns:area,hands_Ns:hands,valid_z_mm:t.z,valid_v_m_s:t.v,
      longest_clear_ms:w ? w.best*dt : null,terminal:last.axes || 'window_end',
      evidence:!rack ? 'free_control' : !w.loaded ? 'unloaded_start' :
        w.best ? 'clearance_observed' : 'no_clearance'}
  })
}
function diagram(data) {
  const out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="875" viewBox="0 0 1160 875" role="img" aria-labelledby="title description">',
    '<title id="title">MotionLab · 卧推载荷与硬拉支撑</title>',
    '<desc id="description">卧推静力分配与自由杆实际受力，硬拉实际手力和支撑力。图中没有新的卧推架仿真。</desc>',
    '<rect width="1160" height="875" fill="#101d29"/>',
    '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
  const light='#ebf5fc',gray='#abc3d7',mint='#4ce1c2',amber='#ffb04c',blue='#8abaff'
  const text=(x,y,str,n=18,c=light,anchor='start')=>out.push(
    '<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+c+'" text-anchor="'+anchor+'">'+str+'</text>')
  const box=(x,y,w,h,c)=>out.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" rx="3"/>')
  const line=(x,y,u,v,c,dash='')=>out.push('<path d="M'+x+' '+y+' L'+u+' '+v+'" stroke="'+c+'" stroke-width="1.5" stroke-dasharray="'+(dash||'none')+'"/>')
  text(40,54,'MotionLab     /     20 kg 杠铃的受力与支撑',33)
  text(40,97,'CPU 140      复算 CPU 138、139 的历史数据     ·     真正的卧推架载荷转移仍待实测',20,gray)
  const result=audit(data)
  text(40,158,'卧推  /  双手静力分配与实际峰值（N）',24)
  text(44,202,'向下分力合计',17,amber)
  text(280,202,'向上分力合计',17,mint)
  text(835,202,'动态峰值',17,blue)
  const factor=1.45,origin=267
  for (const [i,tag] of ['index0','index-10'].entries()) {
    const y=251+i*95
    const sum=k=>result.budgets.filter(x=>x.variant===tag).reduce((s,x)=>s+x[k],0)
    const down=sum('down_N'),up=sum('up_N')
    const row=result.bench.find(x=>x.variant===tag&&x.kg===20&&x.family==='base'&&x.dt_ms===0.125)
    const f=row.peak_N
    text(40,y-10,i?'腕角 −10°':'腕角 0°',18,light)
    box(origin-down*factor,y,down*factor,19,amber)
    box(origin,y,up*factor,19,mint)
    text(origin-down*factor+9,y+16,'−'+down.toFixed(1),16,'#112231')
    text(origin+up*factor-8,y+16,'+'+up.toFixed(1),16,'#112231','end')
    box(835,y,1.08*f,19,blue)
    text(835+1.08*f-9,y+16,f.toFixed(1),16,'#112231','end')
    text(origin,y+45,'静力净值 '+sum('net_N').toFixed(1)+' N',17,gray)
  }
  line(1047,220,1047,380,light,'5 5')
  text(1058,244,'重力',16)
  text(1058,267,'196.2',16)
  text(40,438,'上图为食指重定位组，动态用 0.125 ms 步长。静力解中相反方向的分力在净值中抵消。',17,gray)
  text(40,501,'硬拉  /  双倍静力目标，实际杆重仍为 20 kg',24)
  text(728,501,'双手向上力',17,mint)
  text(876,501,'支撑合力',17,amber)
  text(1000,501,'重力',17,gray)
  for (const [i,name] of ['conventional','sumo'].entries()){
    const xs=read(data.refine_steps).filter(r=>r.variant===name&&r.plan_kg==='40'&&!r.axes)
    const x0=94+554*i, right=x0+455
    const w=16, X=t=>x0+455*t/w,Y=f=>762-f*0.59
    text(x0,551,(i?'相扑':'传统')+'硬拉',20)
    for(const n of [0,100,200,300]){
      line(x0,Y(n),right,Y(n),'#31475a')
      text(x0-12,Y(n)+5,n,15,gray,'end')
    }
    for(const t of [0,4,8,12,16])text(X(t),786,t,15,gray,'middle')
    line(x0,Y(196.2),right,Y(196.2),gray,'6 6')
    const start=result.impulse.find(r=>r.variant===name&&r.demand_kg===40).clear_from_ms
    line(X(start),Y(300),X(start),Y(0),blue,'3 3')
    for(const [col,F] of [[mint,r=>+r.left+(+r.right)],[amber,r=>+r.block_l+(+r.block_r)]]){
      const xy=xs.map(r=>X(+r.ms-0.125).toFixed(2)+','+Y(F(r)).toFixed(2))
      out.push('<polyline stroke="'+col+'" stroke-width="3" fill="none" points="'+xy.join(' ')+'"/>')
    }
    text(x0,821,'首次双侧离架区间始于 '+start+' ms',17,blue)
  }
  text(40,855,'下图纵轴为 N，横轴为 ms。按力的实际采样时刻绘制，剔除越界步。双侧离架只表示瞬时状态。',16,gray)
  out.push('</g></svg>')
  return out.join('\n')+'\n'
}

function loadArchive() {
  const inputs={}
  const fs=require('node:fs')
  for (const [version,keys] of [
    [138,['refine','refine_steps']],
    [139,['contacts','mcp','moments','rollouts','approach']]
  ]) for (const k of keys)
    inputs[k]=fs.readFileSync(__dirname+'/../handbook/cpu-v'+version+'/'+k+'.csv','utf8')
  return inputs
}

module.exports={audit,loadArchive,witness,paired,diagram}
if (require.main === module) {
  check(process.argv.length <= 3, 'usage: node transfer_audit.cjs [paired.csv]')
  const data=loadArchive()
  if (process.argv[2] === '--svg') {
    console.log(diagram(data).trimEnd())
  } else {
    const result=audit(data)
    if (process.argv[2]) {
      const csv=require('node:fs').readFileSync(process.argv[2],'utf8')
      result.privatePairs=paired(csv,read(data.mcp))
    }
    console.log(JSON.stringify(result,null,2))
  }
}
