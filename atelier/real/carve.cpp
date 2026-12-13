#include <cmath>
#include <algorithm>
#include <cstdint>
#include <array>
// Each sample gives an upper bound on the distance from a vehicle surface.
// Evaluate the four closest silhouette cones. Mirrored cameras come from bilateral symmetry.
extern "C" void envelope(int n, const float* cameras,const float* matte,int nx,int ny,int nz,float x0,float y0,float z0,float step,int16_t* out,int threads){
 const int w=1440,h=1080;
 #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
 for(int ix=0;ix<nx;ix++){
  const float x=x0+ix*step;
  for(int iy=0;iy<ny;iy++){
   const float y=y0+iy*step;
   std::array<float,600> a,b,c,d;
   a.fill(1e5f);b.fill(1e5f);c.fill(1e5f);d.fill(1e5f);
   for(int i=0;i<n;i++){
    auto p=&cameras[17*i];
    const float* field=matte+i*w*h;
    for(int j=0;j<2;j++){
     const float yy=j?-y:y;
     const float tx=p[0]*x+p[1]*yy+p[3], ty=p[4]*x+p[5]*yy+p[7],tz=p[8]*x+p[9]*yy+p[11];
     for(int iz=0;iz<nz;iz++){
      float z=z0+step*iz,den=tz+p[10]*z;
      float inv=1.f/den;
      float u=(tx+p[2]*z)*inv,v=(ty+p[6]*z)*inv,r=u*u+v*v;
      float f=p[12]*(1.f+r*(p[13]+p[14]*r));
      float px=p[15]+u*f,py=p[16]+v*f;
      if(px<3 || px>=1436 || py<3 || py>=1076)continue;
      int l=int(px),t=int(py);
      u=px-l;v=py-t;
      const float* q=field+t*w+l;
      float s=((q[0]*(1-u)+u*q[1])*(1-v)+(q[w]*(1-u)+u*q[w+1])*v)*den/f;
      if(s<d[iz]){
       if(s<c[iz]){
        d[iz]=c[iz];
        if(s<b[iz]){
         c[iz]=b[iz];b[iz]=std::max(a[iz],s);a[iz]=std::min(a[iz],s);
        }else c[iz]=s;
       }else d[iz]=s;
      }
     }
    }
   }
   for(int k=0;k<nz;k++){
    // Suppress isolated edge artifacts. Keep a clean single-view supporting plane.
    const float val=std::max(a[k],std::min(b[k],c[k]-2.f)-17.f)*.70f+std::min(b[k],a[k]+10.f)*.30f;
    out[((int64_t)ix*ny+iy)*nz+k]=(int16_t)std::round(std::clamp(val*8.f,-32000.f,32000.f));
   }
  }
 }
}
