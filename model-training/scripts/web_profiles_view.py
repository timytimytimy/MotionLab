"""Portable synchronized comparison of the actual Web reference landmarks."""

import argparse
import json
from pathlib import Path

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MotionLab · 同身高深蹲参考</title>
<style>
body{margin:0;background:#0a1420;color:#ecf3fa;font:16px/1.6 system-ui,sans-serif}main{max-width:1250px;margin:auto;padding:3vw}h1{font-size:clamp(24px,3vw,38px);margin:0}p{color:#aec4d9}small{color:#57e6c7;letter-spacing:.1em}
nav,section{display:flex;gap:14px;flex-wrap:wrap;align-items:center}
button,select{background:#182f44;border:1px solid #38536a;border-radius:9px;padding:10px;color:white;font:inherit}
input{accent-color:#4fe5c3;vertical-align:middle}article{flex:1;min-width:235px;border:1px solid #20364a;background:#0f2030;border-radius:14px;padding:14px;text-align:center}canvas{width:100%;aspect-ratio:340/420;display:block}section{margin:24px 0}b{font-size:21px}aside{font-size:14px;color:#9db4c9}output{color:#ffc580}#phase{flex:1;min-width:165px}
</style><main><small>MOTIONLAB　/　徒手动作参考</small>
<h1>同样的身高，不同的蹲法</h1><p>身高 1717 mm　·　目标重心下降 380 mm　·　髋至颈长度代表躯干长度</p>
<nav><label>站距与脚尖　<select id="stance"><option value="400-30-0">400 mm / 30°</option><option value="400-30-12">400 mm / 30° · 膝内移 12°</option><option value="520-30-0">520 mm / 30°</option><option value="280-15-0">280 mm / 15°</option></select></label>
<label>旋转视角　<input id="az" type="range" min="-90" max="90" value="60"></label>
<button id="front">正面</button><button id="side">侧面</button></nav><section></section>
<nav><button id="go">播放</button><input id="phase" type="range" min="0" max="206" value="92"><output id="time"></output></nav>
<p>Web 个体模型生成的几何参考。显示双侧髋、膝、踝与躯干轴，手臂省略。尚未证明这些身材在 438 路肌肉控制下能完成动作。</p>
<aside>大腿外展几何角取股骨向外的分量相对于矢状面的夹角。膝内移参数为绕髋踝连线旋转的角度。两者均不能直接当作临床髋关节角。未达目标的参考不补帧。</aside></main>
<script>
const bank=DATA,el=id=>document.getElementById(id),phase=el('phase'),az=el('az'),stance=el('stance');
const colors=['#53dfc4','#a8c8ff','#ffbd70'],slots=['长股骨 · 短躯干','标准比例','短股骨 · 长躯干'].map((name,i)=>{
 const card=document.createElement('article');card.innerHTML='<b style="color:'+colors[i]+'">'+name+'</b><aside></aside><canvas width="680" height="840"></canvas><div></div>';document.querySelector('section').append(card);return card})
function draw(){
 const n=+phase.value,a=+az.value*Math.PI/180;
 el('time').textContent=(n*.01).toFixed(2)+' 秒　'+(n<92?'下降':n>92?'起身':'底部')
 slots.forEach((card,i)=>{
 const r=bank[['long_femur','neutral','long_torso'][i]+'-'+stance.value],g=card.querySelector('canvas').getContext('2d'),label=card.querySelector('div')
 g.setTransform(2,0,0,2,0,0);g.clearRect(0,0,340,420);g.lineCap='round';g.lineJoin='round'
 if(!r){card.querySelector('aside').textContent='参考未覆盖此深度';label.textContent='无完整轨迹';return}
 const d=r.profile.subject.actual,f=r.frames[n],mm=x=>Math.round(x*1000)
 card.querySelector('aside').textContent='股骨 '+mm(d.femur)+'　躯干 '+mm(d.hipToNeck)+' mm'
 const project=([x,y,z])=>[165+212*(x*Math.cos(a)+z*Math.sin(a)),363-207*y+32*(z*Math.cos(a)-x*Math.sin(a))]
 function line(p,q,c,w){g.strokeStyle=c;g.lineWidth=w;g.beginPath();g.moveTo(...project(p));g.lineTo(...project(q));g.stroke()}
 function dot(p,c){g.fillStyle=c;g.beginPath();g.arc(...project(p),5,0,2*Math.PI);g.fill()}
 for(let j=-4;j<=4;j++){line([j*.14,0,-.55],[j*.14,0,.55],'#1e394c',1);line([-.56,0,j*.14],[.56,0,j*.14],'#1e394c',1)}
 const H=[0,f[2],f[3]],N=[0,H[1]+d.hipToNeck*Math.cos(f[10]),H[2]+d.hipToNeck*Math.sin(f[10])]
 line(H,N,colors[i],10);dot(N,'white')
 line([-f[1],H[1],H[2]],[f[1],H[1],H[2]],colors[i],7)
 for(const s of (a>0?[1,-1]:[-1,1])){
 const h=[s*f[1],f[2],f[3]],k=[s*f[4],f[5],f[6]],t=[s*f[7],f[8],f[9]],c=(s*a>0?'#7993aa':colors[i])
 line(h,k,c,10);line(k,t,c,8);for(const v of [h,k,t])dot(v,'white')}
 label.textContent='屈膝 '+f[13].toFixed(1)+'°　大腿外展 '+f[12].toFixed(1)+'°'
 })}
let timer=null
function stop(){clearInterval(timer);timer=null;el('go').textContent='播放'}
el('go').onclick=()=>{if(timer){stop();return}phase.value=0;draw();el('go').textContent='暂停';timer=setInterval(()=>{phase.value=+phase.value+1;draw();if(+phase.value===206)stop()},20)}
el('front').onclick=()=>{az.value=0;draw()};el('side').onclick=()=>{az.value=90;draw()}
phase.oninput=()=>{stop();draw()};az.oninput=stance.onchange=draw;draw()
</script></html>"""

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    data = {}
    for line in (root / "cycles.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not row["id"].startswith("sample-"):
            data[row["id"]] = row
    (root / "compare.html").write_text(
        PAGE.replace("DATA", json.dumps(data).replace("<", "\\u003c"))
    )
