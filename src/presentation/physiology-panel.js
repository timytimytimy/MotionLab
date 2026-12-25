import {gripLever} from '../biomechanics/human/grasp.js'
import {axialInterval} from '../biomechanics/human/observables.js'
const n=(x,d=1)=>Number.isFinite(x)?x.toFixed(d):'—'
export const boundaries=['wall','diaphragm','floor']
export function limits(full){
 const axes={elbow:'肘屈伸',...(full?{hip:'髋屈伸',knee:'膝屈伸',ankle:'踝',shoulderX:'肩 X 轴','L5/S1':'腰骶'}:{})}
 const field=(k,label,v)=>'<label>'+label+' %<input type="number" step="any" min="0" max="100" name="'+k+'" value="'+v+'"></label>'
 return '<details class="mvc"><summary>共收缩'+(full?'与腹压边界':'')+' · 可选</summary>'+
  '<p>为跨该轴的正反方向肌束设置激活下限，观察相互抵消的力矩与疲劳。数值用于假设实验。</p>'+
  '<div class="bodyGrid"><label>目标轴<select name="driveAxis">'+Object.entries(axes).map(([v,k])=>'<option value="'+v+'">'+k+'</option>').join('')+
  '</select></label>'+field('driveMin','激活下限',0)+(full?boundaries.map((k,i)=>field(k,['腹壁上限','膈肌上限','盆底上限'][i],100)).join(''):'')+'</div></details>'
}
export function activity(p){
 return p?'<p>主动正向 '+n(p.positive)+' / 反向 '+n(p.negative)+' N·m，双向抵消 '+n(p.cancelled)+' N·m（占总绝对力矩 '+n(p.fraction*100)+'%）。本帧动态单轴范围 '+n(p.min)+' 至 '+n(p.max)+' N·m，不保证能同时满足其他轴。</p>':''
}
export function detail(f,s,open){
 const {physiology:p,tissues,motor:b}=f.simulation
 if(!p)return ''
 const g=b.spine?.gas,w=b.spine?.wall
 const h=p.hip?.[s],socket=b[s].joints.upper_arm?.socket
 const envelope=b.hipCurve?.[s]
 const capacity=envelope?(envelope.maxNm==null?'<p>固定其他关节力矩后，伸髋上界未求得。</p>':
  '<p>保持髋内收、膝、踝力矩和腰大肌张力时，伸髋上界 '+n(envelope.maxNm)+' N·m，余量 '+n(envelope.marginNm)+' N·m。该上界下臀大肌、腘绳肌、大收肌分别贡献 '+['glute','ham','add'].map(k=>n(envelope.contribution[k])).join(' / ')+' N·m。仅为本帧模型上界。</p>'):''
 const hip=h?'<p>伸髋净需求 '+n(h.net)+' N·m，扣除被动后 '+n(h.active)+' N·m，当前单轴伸髋上界 '+n(h.dynamic)+' N·m。负数表示屈髋。'+
  (h.pooled==null?'当前角度超出群体测力范围。':'群体等长参考 '+n(h.pooled)+' N·m（混合膝角，不作个人上限）。')+
  (h.test?.measured!=null?'个人等长插值 '+n(h.test.measured)+' N·m，伸髋肌群驱动上限 '+n(100*h.test.drive)+'%。'+(h.test.measured>h.test.ceiling+.1?'测力超过模型能力，保留差异。':''):h.test?'未覆盖该髋膝角组合，未加角度约束。':'')+'</p>':''
 const support=socket?'<p>肩胛局部前向 '+n(socket.ap)+' N，上向 '+n(socket.superior)+' N。'+
  (socket.deficitN>.01?'超出关节盂支撑范围，保持切向力时所缺轴向分力 '+n(socket.deficitN)+' N。肩反力仅供诊断。':'未扣除关节囊的几何利用率 '+n(socket.rimRatio==null?null:socket.rimRatio*100)+'%。')+'</p>':''
 const passive=socket?'<p>承受切向力 · 关节面 '+n(socket.bedN)+' N，盂唇 '+n(socket.labrumN)+' N，关节囊 '+n(socket.capsuleN)+' N。剩余剪切 '+n(socket.unbalancedShearN)+' N，等效位移 '+n(socket.translationMM,2)+' mm（上限假设 1.7 mm，按体型缩放）。</p>'+
  (socket.referenceRatio>1?'<p>剪压比超过低负荷离体实验参考。重负荷外推尚未验证。</p>':''):''
 const arm=b[s].joints.upper_arm
 const shift=arm?.centre?.localMM,load=f.simulation.inverse?.grip?.internal
 const movement=arm?.centre?'<p>肱骨头相对关节盂 · '+(shift?
  '前向 '+n(shift[0],2)+' mm，上向 '+n(shift[1],2)+' mm。位移估算用于下一帧力臂。':'支撑不足，下一帧不沿用位移。')+'</p>':''
 const chest=arm?.pectoral?'<p>胸大肌张力 · '+arm.pectoral.map((v,i)=>['胸肋中束','锁骨束','下束'][i]+' '+n(v.forceN)+' N').join('，')+'。</p>':''
 const grip=load?'<p>沿杠内力（'+(load.source==='provided'?'输入':'估算')+'） '+n(load.axialN)+' N，正值向外，负值向内。'+
  (load.ratio==null?'':'占单手平均竖向力 '+n(load.ratio*100)+'%。')+'</p>':''
 const hand=load&&arm?.centre&&f.simulation.inverse.grip.contacts.find(c=>c.id==='hand-'+s)
 const lever=hand&&gripLever(hand,f.joints['upper_arm_'+s].world.map((x,i)=>x+arm.centre.offset[i]))
 const torque=lever?.armM!=null?'<p>单手接触力 '+n(lever.forceN)+' N × 对肩垂直力臂 '+n(lever.armM*100)+' cm = '+n(lever.momentNm)+' N·m。仅计三维接触力，净力矩另计掌面力偶、肢段自重和惯性。预设轨迹可能低估峰值。</p>':''
 const distributed=b.ledger.filter(r=>Math.abs(r.bearingNm)>.0001)
 const bearing=distributed.length?'<p>椎间载荷偏心估算 · '+distributed.length+' 个节段使用分布支撑。压力中心由力矩平衡推定，未实测。</p>':''
 const route=b.l?.fibers?.bflh?'<p>后侧链采用分层绕行，深屈髋下的肌腱位置及被动张力为模型估计。</p>':''
 const line=hip+capacity+support+passive+movement+chest+grip+torque+bearing+route+'<p>当前侧最高疲劳 '+n(p.fatigue[s]*100,2)+'%'+(g?' · 躯干 '+n(p.fatigue.spine*100,2)+'%':'')+'（模型状态）</p>'+
  (g?'<p>腹压目标 / 边界可达 / 腹壁虚功折算 '+[g.targetPa,g.pressurePa,w.supportedPa].map(x=>n(x/1000,2)).join(' / ')+' kPa。膈肌驱动 '+n(100*g.diaphragm)+'%，盆底 '+n(100*g.floor)+'%。</p>':'')
 if(!tissues)return line
 if(f.outputs.reaction!=='experimental')return line+'<p>本帧受力未充分确定，暂不展示组织负荷。肌肉表保留部分解。</p>'
 const labels={shoulder:'肩',hip:'髋',knee:'膝',elbow:'肘'},j=tissues[s]
 return line+'<details class="tissueRead" '+(open?'open':'')+'><summary>关节分力'+(g?'与脊柱组织':'')+' · 估算</summary>'+
 '<table><tr><th>部位</th><th>轴向 N</th><th>剪切 N</th><th>轴偏 5° 范围</th></tr>'+
 Object.entries(j).filter(([,v])=>v).map(([k,v])=>'<tr><td>'+labels[k]+'</td><td>'+n(v.axial,0)+'</td><td>'+n(v.shear,0)+'</td><td>'+axialInterval(v,5).map(x=>n(x,0)).join(' 至 ')+'</td></tr>').join('')+
 '</table><p>沿远端骨长轴，正为压缩。肩采用骨网格拟合的关节盂法向，支撑面按椭圆球冠近似。5° 仅用于敏感性测试。'+(j.shoulder?'肩袖向内分力 '+n(j.shoulder.cuffAxial)+' N，已计入肩反力。肩袖单肌激活仍有偏差。':'')+'</p>'+
 (g?'<p>胸廓分区传力。世界坐标向上、向前为正，力矩相对双肩中点。刚度为每节等效值，单位 N·m/°。</p><table><tr><th>节段</th><th>向上 N</th><th>向前 N</th><th>力矩 N·m</th><th>刚度</th></tr>'+
 b.spine.discs.filter(d=>d.rib).map(({name,rib:r})=>'<tr><td>'+name+'</td><td>'+n(r.down)+'</td><td>'+n(r.back)+'</td><td>'+n(r.z*r.down-r.y*r.back)+'</td><td>'+n(r.stiffness,2)+'</td></tr>').join('')+
 '</table><table><tr><th>节段</th><th>压缩 N</th><th>剪切 N</th><th>前 / 后 MPa</th></tr>'+
 b.spine.discs.map(d=>'<tr><td>'+d.name+'</td><td>'+n(d.compression,0)+'</td><td>'+n(d.shear,0)+'</td><td>'+n(d.stress?.front,2)+' / '+n(d.stress?.rear,2)+'</td></tr>').join('')+
 '</table>'+(distributed.length?'<p>肌肉、腹压和组织预载之外的偏心支撑。正值为压力中心向前，范围取自截面全受压假设。</p><table><tr><th>节段</th><th>偏心力矩 N·m</th><th>总偏心 / 限值 mm</th></tr>'+
 b.spine.discs.map(d=>'<tr><td>'+d.name+'</td><td>'+n(d.bearingNm,2)+'</td><td>'+n(d.compression>0?1000*d.discNm/d.compression:null,2)+' / '+n(1000*d.coreM,2)+'</td></tr>').join('')+'</table>':'')+
 (b.spine.discs.some(d=>d.rib?.deltaDown!==undefined)?'<p>肋骨分力与肌肉联合重算，肩带合力和合力矩不变。</p>':'')+
 '<p>椎间盘截面假设值。以下为韧带、筋膜、肌肉、椎间盘的被动力矩（N·m）与局部切线刚度（N·m/rad）。</p><table>'+
 b.spine.discs.map(({name,tissues:t})=>'<tr><td>'+name+'</td><td>'+[t.ligament,t.fascia,t.muscle,t.disc].map(x=>n(x)).join(' / ')+'</td><td>'+n(t.tangent,0)+'</td></tr>').join('')+'</table>':'')+'</details>'
}
