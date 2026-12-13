// Integrate the sharp first external reflection of a rectangular luminaire.
// Each inequality is linearized over a small triangle in projected space.
// Clip the reflected solid angle before integrating over a detector element.
// No image data or fitted image masks are inputs.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double s) const{return {x*s,y*s,z*s};}
 double dot(V t) const{return x*t.x+y*t.y+z*t.z;}
 double mag() const{return dot(*this);}
 V unit() const{return (*this)*(1.0/sqrt(max(1.e-22,mag())));}
 double val(int d) const{return d==0?x:(d==1?y:z);}
};
struct Point {V p,n,r;double x,y,d,c;};
struct Lamp {V lo,hi;};
struct Hit {float x,y,area,co,spread,px,py,pz,rx,ry,rz,t,lamp;};
struct B {double a,b;};
inline B mix(B a,B b,double t){return {a.a+(b.a-a.a)*t,a.b+(b.b-a.b)*t};}
inline double plane(B a,double k0,double k1,double k2){return k0+(k1-k0)*a.a+(k2-k0)*a.b;}
inline int clip(B *a,int n,double k0,double k1,double k2){
 if(k0>=0&&k1>=0&&k2>=0)return n;
 if(k0<0&&k1<0&&k2<0)return 0;
 double v[22]; B b[22];int m=0;
 for(int i=0;i<n;i++)v[i]=plane(a[i],k0,k1,k2);
 for(int i=0,j=n-1;i<n;j=i++){
  if((v[i]<0)!=(v[j]<0))b[m++]=mix(a[j],a[i],v[j]/(v[j]-v[i]));
  if(v[i]>=0)b[m++]=a[i];
 }
 for(int i=0;i<m;i++)a[i]=b[i];
 return m;
}
struct Integrator {
 const Lamp* lights;
 V O,A,B0,C;double f,ox,oy;
 double u0,v0,u1,v1,alpha;
 vector<Hit> ans;
 int count;
 Point point(V p,V n)const{
  V q=p-O,w=q.unit();double a=-n.dot(w),d=C.dot(q);
  return {p,n,w+n*(2*a),ox+f*A.dot(q)/d,oy+f*B0.dot(q)/d,d,a};
 }
 Point mid(const Point& a,const Point& b)const{
  return point((a.p+b.p)*.5,(a.n+b.n).unit());
 }
 // A positive half-space in ray space for a finite face of the box.
 static double boundary(const Point& p,const Lamp& light,int axis,double height,int side,int along,int lower){
  double x=lower?light.lo.val(along):light.hi.val(along);
  double w=(p.p.val(along)-x)*p.r.val(axis)+(height-p.p.val(axis))*p.r.val(along);
  return (lower?side:-side)*w/p.d;
 }
 static double extent(Point a,Point b){return max(abs(a.x-b.x),abs(a.y-b.y));}
 void face(const Point& a,const Point& b,const Point& c,int id,int axis,double height,int side,int level) {
  double s=side;
  if(max({s*a.r.val(axis),s*b.r.val(axis),s*c.r.val(axis)})<=.0001)return;
  const Lamp& l=lights[id];
  int d=(axis+1)%3,e=(axis+2)%3;
  B poly[22]={{0.,0.},{1.,0.},{0.,1.}};int n=3;
  for(int j=0;j<4;j++){
   int t=j<2?d:e,h=j&1;
   n=clip(poly,n,boundary(a,l,axis,height,side,t,h),boundary(b,l,axis,height,side,t,h),boundary(c,l,axis,height,side,t,h));
   if(n<3)return;
  }
  if(level<7){
   const double var=max({(a.n-b.n).mag(),(b.n-c.n).mag(),(a.n-c.n).mag()});
   const double wide=max({extent(a,b),extent(b,c),extent(c,a)});
   // Subdivide if a rapidly changing normal makes the affine hit test inaccurate.
   if((var>.00231 || (wide>4.5&&var>.0005)) && wide>.18){
    auto m=mid(a,b),p=mid(b,c),q=mid(c,a);
    face(a,m,q,id,axis,height,side,level+1);
    face(m,b,p,id,axis,height,side,level+1);
    face(q,p,c,id,axis,height,side,level+1);
    face(m,p,q,id,axis,height,side,level+1);
    return;
   }
  }
  double x0=1.e9,x1=-x0,y0=1.e9,y1=-y0;
  double dx=b.x-a.x,ex=c.x-a.x,dy=b.y-a.y,ey=c.y-a.y;
  double J=abs(dx*ey-dy*ex);
  for(int j=0;j<n;j++){
   double x=a.x+dx*poly[j].a+ex*poly[j].b,y=a.y+dy*poly[j].a+ey*poly[j].b;
   x0=min(x0,x);x1=max(x1,x);y0=min(y0,y);y1=max(y1,y);
  }
  if(x1<u0||y1<v0||x0>u1||y0>v1)return;
  x0=max(u0,x0);x1=min(u1,x1);y0=max(v0,y0);y1=min(v1,y1);
  // Clip each footprint to the pixel box. The exact first moment provides
  // the location for the pair of visibility rays.
  for(int y=int(floor(y0+.5));y<=int(floor(y1+.5));y++)for(int x=int(floor(x0+.5));x<=int(floor(x1+.5));x++){
   B ring[22];for(int j=0;j<n;j++)ring[j]=poly[j];
   int k=clip(ring,n,a.x-x+.5,b.x-x+.5,c.x-x+.5);if(k<3)continue;
   k=clip(ring,k,x+.5-a.x,x+.5-b.x,x+.5-c.x);if(k<3)continue;
   k=clip(ring,k,a.y-y+.5,b.y-y+.5,c.y-y+.5);if(k<3)continue;
   k=clip(ring,k,y+.5-a.y,y+.5-b.y,y+.5-c.y);if(k<3)continue;
   double area2=0.;B g={0.,0.};
   for(int j=0,h=k-1;j<k;h=j++){
    double s0=ring[h].a*ring[j].b-ring[j].a*ring[h].b;
    area2+=s0;g.a+=(ring[h].a+ring[j].a)*s0;g.b+=(ring[h].b+ring[j].b)*s0;
   }
   double area=.5*abs(area2)*J;if(area<1.e-7)continue;
   g.a/=3*area2;g.b/=3*area2;
   double w1=g.a/b.d,w2=g.b/c.d,w0=(1.-g.a-g.b)/a.d,scale=1./(w0+w1+w2);
   V q=(a.p*w0+b.p*w1+c.p*w2)*scale;
   V r=(a.r*w0+b.r*w1+c.r*w2).unit();
   double t=(height-q.val(axis))/r.val(axis);
   if(t<0.||!isfinite(t))continue;
   double co=(a.c*w0+b.c*w1+c.c*w2)*scale;
   // Width on the sensor of the narrow side of the fluorescent.
   int shortdim=(l.hi.val(d)-l.lo.val(d))<(l.hi.val(e)-l.lo.val(e))?d:e;
   double b0=boundary(a,l,axis,height,side,shortdim,0);
   double b1=boundary(b,l,axis,height,side,shortdim,0)-b0;
   double b2=boundary(c,l,axis,height,side,shortdim,0)-b0;
   double grad=hypot(b1*ey-b2*dy,b2*dx-b1*ex)/max(1.e-12,J);
   double band=(l.hi.val(shortdim)-l.lo.val(shortdim))*abs(r.val(axis))/(max(1.e-12,grad)*scale);
   ans.push_back({float(x),float(y),float(area),float(co),float(band),float(q.x),float(q.y),float(q.z),float(r.x),float(r.y),float(r.z),float(t),float(id)});
  }
 }
 void triangle(const Point& a,const Point& b,const Point& c){
  if(max({a.c,b.c,c.c})<=0.||max({a.r.z,b.r.z,c.r.z})<.018)return;
  if(min({a.d,b.d,c.d})<5.)return;
  if(min({a.x,b.x,c.x})>u1||max({a.x,b.x,c.x})<u0||min({a.y,b.y,c.y})>v1||max({a.y,b.y,c.y})<v0)return;
  if((a.p-b.p).mag()+(a.p-c.p).mag()<1.e-10)return;
  // Common ceiling-plane projection lets us reject almost all of the rectangles at once.
  for(int i=0;i<count;i++){
   const auto &l=lights[i];
   auto miss=[&](const Point& p,int d,int k){
    double t=l.lo.z-p.p.z;
    double v=(p.p.val(d)-(k?l.hi.val(d):l.lo.val(d)))*p.r.z+t*p.r.val(d);
    return (k?v:-v)>abs(p.r.val(d))*(l.hi.z-l.lo.z)+.001;
   };
   bool skip=false;
   for(int d=1;d>=0&&!skip;d--)for(int k=0;k<2;k++)
    if(miss(a,d,k)&&miss(b,d,k)&&miss(c,d,k)){skip=true;break;}
   if(skip)continue;
   face(a,b,c,i,2,l.lo.z,1,0);
   V pos=(a.p+b.p+c.p)*(1./3.);
   for(int j=0;j<2;j++){
    if(pos.val(j)<l.lo.val(j))face(a,b,c,i,j,l.lo.val(j),1,0);
    else if(pos.val(j)>l.hi.val(j))face(a,b,c,i,j,l.hi.val(j),-1,0);
   }
  }
 }
};
extern "C" long strips(const V* lights,int nl,const V* vertices,const V* normals,int nv,const int* tris,int nt,
 const V *rows,const double *params,Hit* results,long space){
 Integrator s;
 s.O=rows[0];s.A=rows[1];s.B0=rows[2];s.C=rows[3];
 s.f=params[0];s.ox=params[1];s.oy=params[2];s.u0=params[3];s.v0=params[4];s.u1=params[5];s.v1=params[6];
 s.lights=(const Lamp*)lights;s.count=nl;
 vector<Point> pts(nv);
 for(int i=0;i<nv;i++)pts[i]=s.point(vertices[i],normals[i]);
 for(int i=0;i<nt;i++)s.triangle(pts[tris[3*i]],pts[tris[3*i+1]],pts[tris[3*i+2]]);
 if(s.ans.size()<=space)copy(s.ans.begin(),s.ans.end(),results);
 return s.ans.size();
}
