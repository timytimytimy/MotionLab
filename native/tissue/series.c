// Implicit series equilibrium. Units m, N. Zero velocity on the initial frame.
// Curves are passed in by the adapter. Thread-local to each Web Worker instance.
#define API __attribute__((visibility("default")))
static double curves[1501+301*41+1001], result[6];
API double *tables(void){return curves;}
API double *output(void){return result;}
static double interp(double *p,double x,int last){
 int j=x>=last?last-1:(int)x;
 double y=p[j]+(x-j)*(p[j+1]-p[j]);
 return y>0?y:0;
}
static double tendon(double e){return interp(curves,e*10000,1500);}
static double previous,step,passiveScale;
static double balance(int j,double length,double slack,double opt,double h,double minimum,double e,double a){
 double projected=(length-slack*(1+e))/opt;
 if(projected<0)projected=0;
 double fiber=__builtin_sqrt(projected*projected+h*h);
 if(fiber<minimum)fiber=minimum;
 double c=__builtin_sqrt(1-(h/fiber)*(h/fiber));
 double active=c*interp(curves+1501,fiber*100,300);
 double velocity=step>0?(fiber-previous)/(10*step):0;
 double v=velocity<-1?-1:(velocity>1?1:velocity);
 active*=interp(curves+1501+301*41,(1+v)*500,1000);
 result[5]=velocity;
 double passive=passiveScale*c*interp(curves+1501+301*(1+j),fiber*100,300);
 result[0]=e;result[1]=fiber;result[2]=active;result[3]=passive;result[4]=c;
 return a*active+passive-tendon(e);
}
API double solve(int j,double length,double slack,double opt,double h,double minimum,double a,double last,double dt,double p){
 previous=last;step=dt;passiveScale=p;
 double lo=0,hi=.15;
 if(balance(j,length,slack,opt,h,minimum,0,a)<=0)return 0;
 while(balance(j,length,slack,opt,h,minimum,hi,a)>0&&hi<4)hi*=2;
 for(int k=0;k<34;k++){
  double e=.5*(lo+hi);
  if(balance(j,length,slack,opt,h,minimum,e,a)>0)lo=e;else hi=e;
 }
 return tendon(.5*(lo+hi));
}
API void recover(int j,double length,double slack,double opt,double h,double minimum,double f,double last,double dt,double p){
 previous=last;step=dt;passiveScale=p;
 double lo=0,hi=.15;
 while(tendon(hi)<f&&hi<4)hi*=2;
 if(f>0)for(int k=0;k<36;k++){
  double e=.5*(lo+hi);
  if(tendon(e)<f)lo=e;else hi=e;
 }
 balance(j,length,slack,opt,h,minimum,f>0?.5*(lo+hi):0,0);
}
