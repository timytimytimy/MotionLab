// Small headless z-buffer for the actual model triangles and 3D tendon paths.
// No GPU context is required on a remote machine.
#include <math.h>
#include <stdint.h>
typedef struct {float x,y,z;} V;
static inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V sub(V a,V b){return (V){a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V local(V v,const double *R,const double *t){
    return (V){R[0]*v.x+R[1]*v.y+R[2]*v.z+t[0],
      R[3]*v.x+R[4]*v.y+R[5]*v.z+t[1],R[6]*v.x+R[7]*v.y+R[8]*v.z+t[2]};
}
static inline void put(uint8_t *rgb,int p,float lit,float hot){
    float red=hot<0?207:158+94*hot;
    float green=hot<0?224:81+44*hot;
    float blue=hot<0?226:88-27*hot;
    rgb[p*3]=red*lit;rgb[p*3+1]=green*lit;rgb[p*3+2]=blue*lit;
}
void mesh(int w,int h,uint8_t *rgb,float *z,int nv,int nf,V *pos,V *normal,int *face,
          double *R,double *t,double scale,V *tmp,float *light){
    double zero[]={0,0,0};
    for(int i=0;i<nv;i++){
        tmp[i]=local(pos[i],R,t);
        V n=local(normal[i],R,zero);
        light[i]=.38f+.62f*fmaxf(0,(-.38*n.x-.58*n.y+.72*n.z)/scale);
    }
    for(int i=0;i<nf;i++){
        int ia=face[i*3],ib=face[i*3+1],ic=face[i*3+2];
        V a=tmp[ia],b=tmp[ib],c=tmp[ic],u=sub(b,a),v=sub(c,a);
        float det=u.x*v.y-u.y*v.x;
        if(fabsf(det)<1e-5f)continue;
        int x0=fmaxf(0,ceilf(fminf(a.x,fminf(b.x,c.x)))),x1=fminf(w-1,fmaxf(a.x,fmaxf(b.x,c.x)));
        int y0=fmaxf(0,ceilf(fminf(a.y,fminf(b.y,c.y)))),y1=fminf(h-1,fmaxf(a.y,fmaxf(b.y,c.y)));
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            float r=((x-a.x)*v.y-(y-a.y)*v.x)/det,s=(u.x*(y-a.y)-u.y*(x-a.x))/det;
            if(r<0||s<0||r+s>1)continue;
            int p=y*w+x;
            float depth=a.z+r*u.z+s*v.z;
            if(z[p]>=depth)continue;
            z[p]=depth;
            put(rgb,p,(1-r-s)*light[ia]+r*light[ib]+s*light[ic],-1);
        }
    }
}
void paths(int w,int h,uint8_t *rgb,float *z,int count,V *lines,float *scores){
    for(int i=0;i<count;i++){
        V a=lines[2*i],b=lines[2*i+1],u=sub(b,a);
        float r=scores[2*i],hot=scores[2*i+1],dd=u.x*u.x+u.y*u.y;
        if(dd<1e-6)continue;
        int x0=fmaxf(0,fminf(a.x,b.x)-r),x1=fminf(w-1,fmaxf(a.x,b.x)+r);
        int y0=fmaxf(0,fminf(a.y,b.y)-r),y1=fminf(h-1,fmaxf(a.y,b.y)+r);
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            float t=fminf(1,fmaxf(0,((x-a.x)*u.x+(y-a.y)*u.y)/dd));
            float dx=x-a.x-t*u.x,dy=y-a.y-t*u.y,v=r*r-dx*dx-dy*dy;
            if(v<=0)continue;
            float dz=sqrtf(v),depth=a.z+t*u.z+dz;
            int p=y*w+x;
            if(z[p]>=depth)continue;
            z[p]=depth;
            put(rgb,p,.42f+.56f*fmaxf(0,(-.3f*dx-.52f*dy+.79f*dz)/r),hot);
        }
    }
}
