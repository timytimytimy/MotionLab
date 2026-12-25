import {readFileSync} from "node:fs";

function summary(read) {
  function rows(n,filename) {
    const [header,...data]=read('cpu-v'+n+'/'+filename+'.csv').trim().split(/\r?\n/);
    const keys=header.split(',');
    return data.map(line=>{
      const fields=line.split(',');
      if(fields.length!==keys.length)throw Error('columns');
      return Object.fromEntries(keys.map((k,i)=>[k,fields[i]]));
    });
  }
  const clips=rows(33,'cross');
  const modesIK=['ik','pelvis'];
  const data=rows(33,'ik').map(r=>{
    const alt=rows(33,'pel').find(t=>t.case===r.case);
    const angles=modesIK.map(mode=>clips.find(t=>t.case===r.case&&t.mode===mode).mae_deg);
    return [[r.max_speed_rad_s,alt.max_speed_rad_s],angles];
  });
  const a=rows(34,'pitch_0.25');
  const modes=['host','no_rotor','shape','shape_no_rotor'];
  const grip=modes.map(mode=>['r','l'].map(side=>rows(31,'native_'+side).find(x=>x.mode===mode&&x.step_ms==='0.25').peak_contact_mm));
  const knee=[46,62,90].map(deg=>[0,1].map(code=>a.find(x=>+x.angle_deg===deg&&+x.source_only===code).max_curve_mm));
  if (data.length!==6 || clips.length!==12 || a.length!==6)throw Error('missing trial');
  const names=['A1','A2','A3','B1','B2','B3'];
  function group(x,y,title,legend,labels,values,cap) {
    if (values.length!==labels.length)throw Error('count');
    return '<g transform="translate('+x+' '+y+')"><rect width="454" height="300" fill="#192d41" rx="14"/><text x="20" y="34" font-size="20">'+title+'</text><text x="20" y="62" fill="#59d3c5">'+legend[0]+'</text><text x="196" y="62" fill="#ffc379">'+legend[1]+'</text>'+
    values.map((pair,i)=>{
      const h=206/values.length;
      const y=79+(i+.5)*h;
      return '<text x="20" y="'+(y+5)+'">'+labels[i]+'</text>'+pair.map((v,j)=>{
        const w=260*Number(v)/cap, b=y+(j?3:-10);
        if(!v || !Number.isFinite(w)||w>260||w<0)throw Error('range');
        return '<g fill="'+(j?'#ffc379':'#59d3c5')+'"><rect x="114" y="'+b+'" width="'+w+'" height="8" rx="2"/><text x="'+(120+w)+'" y="'+(b+9)+'" font-size="12">'+Number(v).toFixed(3)+'</text></g>';
      }).join('');
    }).join('')+'</g>';
  }
  return '<svg xmlns="http://www.w3.org/2000/svg" width="962" height="761" viewBox="0 0 962 761"><rect width="962" height="761" fill="#0c1c2a"/><g font-family="sans-serif" font-size="14" fill="#edf6fb"><text x="20" y="37" font-size="24">MotionLab　训练前物理与数据复核</text><text x="20" y="64" fill="#c4d2e0">上排为 0.25 ms 步长仿真。下排为两人各三次徒手深蹲的重定向，A、B 区分受试者。</text>'+
  group(18,86,'5 kg 短杠最大穿透 · mm',['右手','左手'],['原模型','去附加惯量','改指段惯量','两项同改'],grip,24)+
  group(490,86,'膝从属平移最大偏差 · mm',['曲线范围限位','只保留主轴限位'],['屈膝 46°','屈膝 62°','屈膝 90°'],knee,6)+
  group(18,401,'拟合关节峰值角速度 · rad/s',['原目标重拟合','加骨盆标志点'],names,data.map(t=>t[0]),40)+
  group(490,401,'胸廓前倾平均绝对误差 · °',['原目标重拟合','加骨盆标志点'],names,data.map(t=>t[1]),30)+
  '<text x="20" y="735" fill="#c4d2e0">指段改变含质心和主轴。膝曲线按浮基俯仰初姿测量。胸廓角度用未参与拟合的四个标志点复核。</text></g></svg>\n';
}

process.stdout.write(summary(p=>readFileSync(new URL('../handbook/'+p,import.meta.url),'utf8')));
