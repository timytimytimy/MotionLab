// One free-body Newton-Euler evaluation per row. World space, SI.
// Incoming quaternion relative rotations are shortest-arc world rotations.
__attribute__((import_module("env"), import_name("atan2"))) extern double atan2(double,double);
static double data[64][32];
__attribute__((export_name("buffer"))) double *buffer(void){return data[0];}
static void rate(const double *a,const double *b,double *w,double dt){
 double c=0,n=0;
 for(int j=0;j<4;++j)c+=a[j]*b[j];
 for(int j=0;j<3;++j){
  int k=(j+1)%3,l=(j+2)%3;
  w[j]=b[j]*a[3]-a[j]*b[3]+a[k]*b[l]-a[l]*b[k];
  n+=w[j]*w[j];
 }
 n=__builtin_sqrt(n);
 double r=(n<1e-12?2:2*atan2(n,__builtin_fabs(c))/n)*(c<0?-1:1)/dt;
 for(int j=0;j<3;++j)w[j]*=r;
}
__attribute__((export_name("solve"))) void solve(int size,double dt){
 for(int i=0;i<size&&i<64;++i){
  // mass, principal moments, 3 x [com(3), orientation(4)], outputs
  double *p=data[i],*q=p+14;
  double u[3],v[3],w[3],alpha[3],H[3]={0},T[3]={0};
  rate(p+7,q,u,dt);rate(q,p+21,v,dt);
  for(int j=0;j<3;++j){
   w[j]=(v[j]+u[j])/2;alpha[j]=(v[j]-u[j])/dt;
   p[28+j]=p[0]*((p[18+j]-2*p[11+j]+p[4+j])/(dt*dt)+(j==1?9.81:0));
  }
  for(int j=0;j<3;++j){
   int k=(j+1)%3,l=(j+2)%3;
   double axis[3],spin=0,acc=0;
   axis[j]=1-2*(q[k]*q[k]+q[l]*q[l]);
   axis[k]=2*(q[j]*q[k]+q[3]*q[l]);
   axis[l]=2*(q[j]*q[l]-q[3]*q[k]);
   for(int h=0;h<3;++h){spin+=w[h]*axis[h];acc+=alpha[h]*axis[h];}
   for(int h=0;h<3;++h){H[h]+=p[j+1]*axis[h]*spin;T[h]+=p[j+1]*axis[h]*acc;}
  }
  for(int j=0;j<3;++j){
   int k=(j+1)%3,l=(j+2)%3;
   p[25+j]=T[j]+w[k]*H[l]-w[l]*H[k];
  }
 }
}
