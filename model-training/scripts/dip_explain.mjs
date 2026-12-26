// Rebuild the public 40 mm inspector from accepted, unperturbed windows.
// Node built-ins only. No interpolation between controllers or simulation steps.
function assemble(read, ms) {
  const states = read('152/states');
  const key = 'dip-ankle-' + ms + '-0';
  const a = states.cases['dip-original-' + ms + '-0'];
  const b = states.cases[key];
  const base = read('149/warm-dip-' + ms);
  const ankle = read('152/' + key);
  const loads = read('152/loads-' + key);
  function check(ok, label) {
    if (!ok) throw Error(ms + ' ms / ' + label);
  }
  function near(x, y, eps = 1e-7) { return Math.abs(x - y) < eps; }
  function schema(d, expected) {
    check(d.columns.join(' ') === expected, 'column order');
  }
  schema(states, 'ms drop_mm dx_mm vx_mm_s pitch_deg pitch_speed_deg_s T12_L1_deg lumbar_deg hip_r_deg knee_r_deg ankle_r_deg bottom lock T12_demand lumbar_demand T12_pitch_derivative lumbar_pitch_derivative');
  schema(base, 'ms drop_mm dx_mm knee_deg support_N slip_mm err_z_Ns bottom lock');
  schema(ankle, 'ms drop_mm x_mm vx_m_s capture_mm cop_mm rear_edge_mm front_edge_mm fx_N fz_N rear_r_N rear_l_N front_r_N front_l_N ankle_r_Nm ankle_l_Nm hip_r_Nm hip_l_Nm err_x_Ns err_z_Ns bottom stable knee_deg slip_mm torso_rad_s lock push_Ns net_x_error_Ns gap_l_mm gap_r_mm pivot_error_mm pitch_rad pitch_rate_rad_s max_extra_request');
  schema(loads, 'ms hip_Nm knee_Nm ankle_Nm glmax2_r_N glmax2_r_Nm glmax2_r_activation vaslat_r_N vaslat_r_Nm vaslat_r_activation semimem_r_N semimem_r_Nm semimem_r_activation soleus_r_N soleus_r_Nm soleus_r_activation max_error_Nm');
  check(base.source === 'warm' && base.goal_mm === 40 && ankle.mode === 'ankle' &&
    ankle.valid_end && ankle.force_N === 0 && ankle.impulse_Ns === 0 &&
    ankle.attempts === ankle.valid && ankle.valid === loads.trace.length, 'identity');
  const round = v => +v.toFixed(8);
  function curve(state, d, extra) {
    const n = d.valid;
    check(d.ms === ms && d.task === 'dip' && d.success && state.success &&
      d.reason === 'recovered' && state.reason === d.reason &&
      d.trace.length === n && state.trace.length === n + 1 &&
      d.stop_ms === 10 * n && state.stop_ms === d.stop_ms, 'termination');
    let lock = 0, bottom = 0;
    const rows = d.trace.map((x, i) => {
      const q = state.trace[i + 1];
      const t = (i + 1) * 10;
      const f = extra ? loads.trace[i] : null;
      check(x.length === d.columns.length && q.length === states.columns.length &&
        x.every(Number.isFinite) && q.every(Number.isFinite), 'nonfinite');
      check(x[0] === t && q[0] === t && near(x[1], q[1], .001), 'clock or depth');
      const reached = x[extra ? 20 : 7];
      const streak = x[extra ? 25 : 8];
      check([0, 1].includes(reached) && reached >= bottom && reached === q[11] &&
        (!reached || bottom || (x[1] >= 40 && x[extra ? 22 : 3] > 20)), 'depth gate');
      check(lock < 50 && [0, lock + 1].includes(streak) && streak === q[12] &&
        (!streak || (reached && Math.abs(x[1]) < 25)), 'streak');
      const support = x[extra ? 9 : 4];
      check(support > 0, 'support');
      if (extra) {
        check(f.length === loads.columns.length && f.every(Number.isFinite) &&
          f[0] === t && f[16] >= 0 && f[16] <= 1e-7 &&
          near(f[1], x[16]) && near(f[3], x[14]), 'moment or timestamp');
        check([4,7,10,13].every(j => f[j] >= 0 && f[j+2] >= 0 && f[j+2] <= 1), 'muscle');
        check(near(x[10]+x[11]+x[12]+x[13], support) && x[26] === 0 &&
          near(x[3]*1000, q[3], .001) && (bottom || !x.slice(30).some(Boolean)) &&
          streak === (x[21] && reached ? lock+1 : 0), 'foot or feedback');
      } else check(near(x[2], q[2], .001), 'foot-relative COM');
      bottom = reached;
      lock = streak;
      // Post-window kinematics. Forces and moments are means over (t-10,t].
      return {
        t, drop:round(x[1]), offset:round(q[2]), pitch:round(q[4]),
        t12:round(q[6]), lumbar:round(q[7]), hip:round(q[8]),
        knee:round(q[9]), ankle:round(q[10]), support:round(support),
        error:round(x[extra ? 19 : 6]), reached, stable:lock*10,
        left: extra ? round(x[11]+x[13]) : null,
        right: extra ? round(x[10]+x[12]) : null,
        moments: f ? f.slice(1,4).map(round) : null,
        muscles: f ? [4,7,10,13].map(j => f.slice(j,j+3).map(round)) : null
      };
    });
    check(lock === 50 && near(Math.max(...rows.map(r => r.drop)), d.peak_drop_mm), 'peak');
    return rows;
  }
  const original = curve(a, base, false);
  const control = curve(b, ankle, true);
  const split = b.paired_windows;
  check(Number.isInteger(split) && split > 0 &&
    split === original.findIndex(r => r.reached) + 1 &&
    split === control.findIndex(r => r.reached) + 1, 'paired windows');
  for (let i = 0; i <= split; i++) {
    check(a.trace[i].slice(0,13).every((v,j) => b.trace[i][j] === v), 'common prefix');
    if (i) check(near(original[i-1].support,control[i-1].support), 'shared force');
  }
  check(original[split].drop !== control[split].drop, 'no intervention');
  return {ms, split, original, control};
}

function plot(d, index) {
  const series = [d.original, d.control], colors = ['#175EAC','#AB4A15'];
  const n = d.control.length;
  const x = i => 50 + i * 390 / (n - 1);
  const fmt = (v, digits) => v === undefined ? '已结束' : v.toFixed(digits);
  const panels = [
    ['重心下降','drop','mm',0,50,2],
    ['重心相对双足的水平位置','offset','mm',-50,50,1],
    ['右膝屈曲','knee','°',0,45,1],
    ['双足竖直反力','support','N',500,1200,0]
  ];
  let svg = '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="550" viewBox="0 0 940 550" style="font-family:system-ui,sans-serif" role="img" aria-label="原策略与踝反馈对照的重心、膝角及双足竖直反力">';
  const label = (x,y,s,size=13,fill='#415568',anchor='start',weight=450) =>
    '<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+fill+'" text-anchor="'+anchor+'" font-weight="'+weight+'">'+s+'</text>';
  const line = (x,y,x2,y2,color,dash='') =>
    '<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
  svg += '<rect width="940" height="550" rx="16" fill="#fff"/>';
  svg += label(22,34,'徒手蹲起   /   40 mm',21,'#172F49','start',700);
  svg += label(247,33,'物理步长 '+d.ms+' ms   ·   当前 '+ (index+1)*10+' ms',15);
  svg += label(678,33,'● 原策略',15,colors[0]) + label(782,33,'● 手写踝反馈',15,colors[1]);
  panels.forEach(([name,k,unit,lo,hi,digits],panel) => {
    const y = v => 178 - (v-lo)*117/(hi-lo);
    svg += '<g transform="translate('+(panel%2*464+8)+' '+(Math.floor(panel/2)*222+52)+')">';
    svg += label(12,25,name+'  /  '+unit,16,'#172F49','start',600);
    for (const v of [lo,(lo+hi)/2,hi]) {
      svg += label(42,y(v)+5,v,12,'#51687C','end') + line(50,y(v),440,y(v),'#DEE6ED');
    }
    for (const t of [10,420,800,1200]) svg += label(x(t/10-1),199,t,12,'#51687C','middle');
    svg += label(440,199,'ms',12,'#51687C','end');
    svg += line(x(d.split-1),56,x(d.split-1),178,'#8294A4','4 4');
    svg += line(x(index),56,x(index),178,'#142D42');
    series.forEach((arr,j) => {
      const c = colors[j], value = arr[index]?.[k];
      const points = arr.map((r,i) => x(i).toFixed(2)+','+y(r[k]).toFixed(2)).join(' ');
      svg += '<polyline fill="none" stroke="'+c+'" stroke-width="2.6" points="'+points+'"/>';
      svg += label(343+j*96,27,fmt(value,digits),16,c,'end',650);
      if (value !== undefined) svg += '<circle cx="'+x(index)+'" cy="'+y(value)+'" r="4" fill="'+c+'" stroke="white"/>';
    });
    svg += '</g>';
  });
  return svg + label(22,523,'虚线为首次达深，实线为选中窗口。两组从第 43 窗起分开记录。所有数值均为仿真估计。',14) + '</svg>';
}

function viewer(document, timer, data, plot) {
  const el = id => document.getElementById(id);
  const f = (x,n=1) => x == null ? '—' : x.toFixed(n);
  let i = 46, running = null;
  const batch = () => data[Number(el('step').value)];
  function draw() {
    const d = batch();
    const a = d.original[i], b = d.control[i];
    el('chart').innerHTML = plot(d, i);
    el('clock').textContent = b.t+' ms';
    el('slider').value = i;
    el('slider').max = d.control.length-1;
    el('marker').textContent = (i < d.split ? '共同阶段' : '两组已分开') + (!a ? ' · 原策略已结束' : '');
    let html = '';
    for (const [title,k,n] of [
      ['重心下降 / mm','drop',2],['相对双足水平位置 / mm','offset',2],
      ['躯干相对初始倾角 / °','pitch',2],['T12/L1 屈伸 / °','t12',2],
      ['腰椎屈伸坐标 / °','lumbar',2],['右髋屈曲 / °','hip',2],
      ['右膝屈曲 / °','knee',2],['右踝角 / °','ankle',2],
      ['双足竖直反力 / N','support',1],['左足竖直反力 / N','left',1],
      ['右足竖直反力 / N','right',1],['竖直动量残差 / N·s','error',6],
      ['连续稳定 / ms','stable',0]
    ]) html += '<tr><td>'+title+'</td><td class="blue">'+f(a?.[k],n)+'</td><td class="rust">'+f(b[k],n)+'</td></tr>';
    el('body').innerHTML = html;
    const joints = ['髋','膝','踝'];
    el('moment').innerHTML = b.moments.map((v,j) =>
      '<div>'+joints[j]+'<b>'+f(v,2)+'</b></div>').join('');
    el('muscles').innerHTML = b.muscles.map(([force,moment,activation],j) =>
      '<tr><td>'+['臀大肌第 2 束','股外侧肌','半膜肌','比目鱼肌'][j]+'</td><td>'+
      f(100*activation,2)+'%</td><td>'+f(force,1)+'</td><td>'+
      ['髋','膝','膝','踝'][j]+' '+f(moment,2)+'</td></tr>').join('');
    const remainder = b.moments[1]-b.muscles[1][1]-b.muscles[2][1];
    el('knee').textContent = '右膝其余肌束合计 '+f(remainder,2)+' N·m。屈曲为正，伸展为负。';
  }
  function stop() {
    if (running !== null) timer.clearInterval(running);
    running = null;
    el('play').textContent = '播放 ¼×';
  }
  function go(index) {
    stop();
    i = Math.max(0,Math.min(index,batch().control.length-1));
    draw();
  }
  el('play').onclick = () => {
    if (running !== null) return stop();
    if (i === batch().control.length-1) go(0);
    el('play').textContent = '暂停';
    running = timer.setInterval(() => {
      ++i;
      draw();
      if (i === batch().control.length-1) stop();
    }, 40);
  };
  el('step').onchange = () => go(i);
  el('slider').oninput = e => go(Number(e.target.value));
  el('prev').onclick = () => go(i-1);
  el('next').onclick = () => go(i+1);
  el('split').onclick = () => go(batch().split-1);
  el('low').onclick = () => {
    const r = batch().original;
    go(r.findIndex(z => z.drop === Math.max(...r.map(v => v.drop))));
  };
  el('stand').onclick = () => go(batch().original.length-1);
  draw();
}

function page(data) {
  return `<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MotionLab · 徒手蹲起受力回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:#193349;font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:20px}h1{font-size:clamp(23px,4vw,32px);margin:0}h2{font-size:18px;margin:0 0 12px}
p{color:#4a6274;margin:8px 0 16px}header,nav,.time,#moment{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
header{justify-content:space-between}button,select{font:inherit;color:inherit;background:white;border:1px solid #c6d3dd;padding:6px 12px;border-radius:9px;cursor:pointer}
button:hover{background:#eaf1f8}#play{background:#153c61;color:white;min-width:86px}
#chart{overflow:auto}svg{display:block;width:100%;height:auto;min-width:665px}article,.toolbar{background:white;border-radius:14px;padding:18px}
.toolbar{position:sticky;top:4px;z-index:1;margin:0 0 12px;box-shadow:0 2px 8px #18355412}
.time{margin-top:10px}input{flex:1;min-width:120px;accent-color:#175EAC;cursor:pointer}#clock{min-width:80px;font-size:18px}#marker{font-size:13px}
section{display:grid;grid-template-columns:1fr 1.1fr;gap:12px;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:14px}
td,th{text-align:right;padding:6px 2px;border-bottom:1px solid #edf1f5}th{font-weight:550;color:#456079}td:first-child,th:first-child{text-align:left}
.blue{color:#175EAC}.rust{color:#AB4A15}#moment div{flex:1;padding:9px 12px;background:#fff6ef;border-radius:10px}
#moment b{display:block;font-size:20px}article p,footer{font-size:13px;color:#495d70}
@media(max-width:800px){section{grid-template-columns:1fr}main{padding:10px}article,.toolbar{padding:12px}table{font-size:13px}button{padding:5px 8px}}
</style></head>
<body><main>
<header><h1>小幅蹲起的动作与受力</h1><label>物理步长 <select id="step"><option value="0">0.5 ms</option><option value="1">0.25 ms</option></select></label></header>
<p>无负重，无推力。比较搜索初值与达深后加入手写踝反馈的两次仿真。目标为重心下降 40 mm，起身后连续稳定 500 ms。</p>
<div class="toolbar"><nav>
<button id="play">播放 ¼×</button><button id="prev">前一窗</button><button id="next">后一窗</button>
<button id="split">首次达深</button><button id="low">原策略最低点</button><button id="stand">原策略完成</button>
</nav><div class="time"><b id="clock"></b><input id="slider" aria-label="逐窗回放" type="range" min="0" max="132" step="1"><span id="marker"></span></div></div>
<div id="chart"></div>
<section>
<article><h2>动作与地面反力</h2><table><thead><tr><th>窗口末时刻</th><th class="blue">原策略</th><th class="rust">踝反馈</th></tr></thead><tbody id="body"></tbody></table></article>
<article><h2 class="rust">踝反馈对照 · 右侧肌肉合力矩 / N·m</h2>
<div id="moment"></div>
<p>只展示对照组记录到的右侧肌肉量。原策略缺少同回合的分肌记录。此处合力矩来自肌肉对关节轴的贡献，未包含其他关节载荷。</p>
<table><thead><tr><th>右侧肌束</th><th>激活</th><th>张力 N</th><th>贡献 N·m</th></tr></thead><tbody id="muscles"></tbody></table>
<p id="knee"></p>
<h2>如何读这组数据</h2>
<p>角度、重心与激活取每个 10 ms 窗的末值。反力、张力和力矩取该窗均值。水平位置相对双足标记均值，沿模型前方为正。躯干角为相对初始值的变化。</p>
<p>破折号表示未记录或该回合已结束。未独立计算关节反力、腰椎剪切力和完整关节净矩。模型输出不能替代真人测量。</p>
</article></section>
<footer>MotionLab · CPU 154　来源为 CPU 149 与 CPU 152 公开仿真摘要。曲线回放不包含人体网格或私有权重。每种步长各一组，不能推断泛化能力。</footer>
</main><script>
const data = ${JSON.stringify(data)};
${plot.toString()}
${viewer.toString()}
viewer(document, window, data, plot);
</script></body></html>
`;
}

function verify(read, html) {
  const datasets = [.5,.25].map(ms => assemble(read, ms));
  const assert = (ok,label) => { if (!ok) throw Error(label); };
  assert(page(datasets) === html, 'outdated inspector');
  const nodes = {};
  for (const m of html.matchAll(/ id="(\w+)"/g)) nodes[m[1]] = {value:'0'};
  const doc = {getElementById:id => nodes[id]};
  let tick;
  const timer = {setInterval(fn){ tick=fn; return 1; },clearInterval(){tick=null;}};
  viewer(doc,timer,datasets,plot);
  for (let j=0;j<2;j++) {
    nodes.step.value = String(j);
    nodes.step.onchange();
    const d = datasets[j];
    for (let i=0;i<d.control.length;i++) {
      nodes.slider.oninput({target:{value:String(i)}});
      assert(nodes.clock.textContent === (i+1)*10+' ms', 'frame');
      assert(!/NaN|undefined|Infinity/.test(nodes.chart.innerHTML+nodes.body.innerHTML+
        nodes.muscles.innerHTML+nodes.knee.textContent+nodes.moment.innerHTML), 'nonfinite UI');
      assert(nodes.muscles.innerHTML.includes(d.control[i].muscles[1][0].toFixed(1)),'force cell');
      assert(nodes.chart.innerHTML.includes('已结束') === (i>=d.original.length),'missing state');
    }
    nodes.split.onclick();
    assert(nodes.clock.textContent === '420 ms','depth');
    nodes.low.onclick();
    assert(nodes.clock.textContent === '470 ms','low');
    nodes.stand.onclick();
    assert(nodes.clock.textContent === '1310 ms','stop');
    nodes.play.onclick();
    tick(); tick();
    assert(tick === null && nodes.clock.textContent === '1330 ms','playback stop');
    nodes.play.onclick();
    assert(nodes.clock.textContent === '10 ms','restart');
    nodes.next.onclick();
    assert(tick === null && nodes.clock.textContent === '20 ms','next');
    nodes.prev.onclick();
    assert(nodes.clock.textContent === '10 ms','previous');
    for (const [path,mutate] of [
      ['149/warm-dip-'+d.ms, z => { z.trace[50][0]++; }],
      ['152/states', z => { z.cases['dip-ankle-'+d.ms+'-0'].trace[40][4]++; }],
      ['152/loads-dip-ankle-'+d.ms+'-0', z => { z.trace[44][9]=1.2; }],
      ['152/loads-dip-ankle-'+d.ms+'-0', z => { z.trace[44][1]++; }],
      ['152/dip-ankle-'+d.ms+'-0', z => { z.trace[41][10]++; }],
      ['152/dip-ankle-'+d.ms+'-0', z => { z.force_N=20; }],
      ['149/warm-dip-'+d.ms, z => { z.trace.pop(); }]
    ]) {
      let rejected = false;
      try {
        assemble(p => {
          const z = read(p);
          if (p === path) mutate(z);
          return z;
        },d.ms);
      } catch { rejected = true; }
      assert(rejected,'accepted alteration '+path);
    }
  }
  return 'Verified 528 windows, 266 viewer positions, 14 negative controls';
}

import {readFileSync,writeFileSync} from 'node:fs';
const root = new URL('../handbook/',import.meta.url);
const read = p => JSON.parse(readFileSync(new URL('cpu-v'+p+'.json',root),'utf8'));
const file = new URL('cpu-v154.html',root);
const figure = new URL('cpu-v154.svg',root);
const data = [.5,.25].map(h => assemble(read,h));
const snapshot = plot(data[0],46)+'\n';
if (process.argv[2] === '--build') {
  writeFileSync(file,page(data));
  writeFileSync(figure,snapshot);
} else if (process.argv.length !== 2) throw Error('expected --build or no arguments');
if (readFileSync(figure,'utf8') !== snapshot) throw Error('outdated SVG');
console.log(verify(read,readFileSync(file,'utf8')));
