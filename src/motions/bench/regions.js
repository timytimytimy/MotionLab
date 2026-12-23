// An anatomical region can cover multiple bundles or multiple display meshes.
// The colour represents the sum of active tensions for this region, per side.
export const regions=[
  ['胸大肌 · 锁骨束',[17],['pectoralis_major_clavicular']],
  ['胸大肌 · 胸肋部',[18,19],['pectoralis_major_sternocostal','pectoralis_major_abdominal']],
  ['胸小肌',[23],['pectoralis_minor']],
  ['三角肌 · 前束',[11],['deltoid_anterior']],
  ['三角肌 · 中束',[13],['deltoid_lateral']],
  ['三角肌 · 后束',[12],['deltoid_posterior']],
  ['肱三头肌 · 长头',[30],['triceps_long']],
  ['前锯肌',[4,5,6],['serratus_anterior']],
  ['菱形肌',[7,8],['rhomboids']],
  ['斜方肌 · 上部',[1,3],['trapezius_upper']],
  ['斜方肌 · 中部',[0],['trapezius_middle']],
  ['斜方肌 · 下部',[2],['trapezius_lower']],
  ['肩胛提肌',[9],['levator_scapulae']],
  ['冈上肌',[28,29],['supraspinatus']],
  ['冈下肌',[21,22],['infraspinatus']],
  ['肩胛下肌',[25,26,27],['subscapularis']],
  ['小圆肌',[24],['teres_minor']],
  ['大圆肌',[20],['teres_major']],
  ['喙肱肌',[10],['coracobrachialis']],
  ['背阔肌',[14,15,16],['latissimus_dorsi']],
  ['肱二头肌 · 长头',[31],['biceps_brachii_long']],
  ['肱二头肌 · 短头',[32],['biceps_brachii_short']],
]
export const total=(values,ids)=>ids.reduce((a,i)=>a+values[i],0)

