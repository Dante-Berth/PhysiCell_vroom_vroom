// Standalone 2D LOD sweep kernels on a raw SoA field soa[s*nv + j*nx + i].
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
typedef std::vector<double> V;
static int nx=63, ny=63, ns=5; static int nv;
static std::vector<int> subs={0,1,3,4};
static V dx, cx, dy, cy, c1, idx, idy;   // [i*ns+s]
static void setup(double dt){
  double D[5]={3,3,0,2,0.003}, L[5]={0.001,0.001,0.05,0.1,0.01};
  dx.assign(nx*ns,0); cx=dx; dy.assign(ny*ns,0); cy=dy; c1.assign(ns,0);
  for(int s=0;s<ns;s++){
    double k1=dt*D[s], k2=0.5*dt*L[s], k3=1+2*k1+k2, k3a=1+k1+k2; c1[s]=k1;
    for(int pass=0;pass<2;pass++){ int n= pass?ny:nx; V&d= pass?dy:dx; V&c= pass?cy:cx;
      for(int i=0;i<n;i++){d[i*ns+s]= (i==0||i==n-1)?k3a:k3; c[i*ns+s]=-k1;}
      c[s]/=d[s]; for(int i=1;i<n;i++){ d[i*ns+s]+=k1*c[(i-1)*ns+s]; c[i*ns+s]/=d[i*ns+s]; } }
  }
  idx.resize(dx.size()); idy.resize(dy.size());
  for(size_t q=0;q<dx.size();q++) idx[q]=1.0/dx[q];
  for(size_t q=0;q<dy.size();q++) idy[q]=1.0/dy[q];
}
// ---- x sweeps
static void x_old(double* __restrict__ p){
  for(int j=0;j<ny;j++){ int n0=j*nx;
    for(int s:subs) p[s*nv+n0]/=dx[s];
    for(int i=1;i<nx;i++){int n=n0+i; for(int s:subs){ p[s*nv+n]+=c1[s]*p[s*nv+n-1]; p[s*nv+n]/=dx[i*ns+s]; }}
    for(int i=nx-2;i>=0;i--){int n=n0+i; for(int s:subs) p[s*nv+n]-=cx[i*ns+s]*p[s*nv+n+1]; } }
}
template<int XR, bool INV> static void x_blk(double* __restrict__ p){
  static thread_local V bs; bs.resize((size_t)nx*XR); double* __restrict__ b=bs.data();
  for(int j0=0;j0<ny;j0+=XR){ int nr= j0+XR<=ny?XR:ny-j0;
    for(int s:subs){ double* pl=p+s*nv+j0*nx;
      for(int r=0;r<nr;r++) for(int i=0;i<nx;i++) b[i*XR+r]=pl[r*nx+i];
      for(int r=nr;r<XR;r++) for(int i=0;i<nx;i++) b[i*XR+r]=0;
      const double k=c1[s];
      for(int r=0;r<XR;r++) b[r]= INV? b[r]*idx[s] : b[r]/dx[s];
      for(int i=1;i<nx;i++){ const double d=dx[i*ns+s], id=idx[i*ns+s]; double* c=b+i*XR; const double* q=c-XR;
        #pragma omp simd
        for(int r=0;r<XR;r++) c[r]= INV? (c[r]+k*q[r])*id : (c[r]+k*q[r])/d; }
      for(int i=nx-2;i>=0;i--){ const double cc=cx[i*ns+s]; double* c=b+i*XR; const double* q=c+XR;
        #pragma omp simd
        for(int r=0;r<XR;r++) c[r]-=cc*q[r]; }
      for(int r=0;r<nr;r++) for(int i=0;i<nx;i++) pl[r*nx+i]=b[i*XR+r]; } }
}
// all substrates interleaved in buffer: b[(i*NS4 + si)*XR + r]
template<int XR, bool INV> static void x_blk_all(double* __restrict__ p){
  const int NS4=subs.size();
  static thread_local V bs; bs.resize((size_t)nx*XR*NS4); double* __restrict__ b=bs.data();
  for(int j0=0;j0<ny;j0+=XR){ int nr= j0+XR<=ny?XR:ny-j0;
    for(int si=0;si<NS4;si++){ int s=subs[si]; double* pl=p+s*nv+j0*nx;
      for(int r=0;r<nr;r++) for(int i=0;i<nx;i++) b[(i*NS4+si)*XR+r]=pl[r*nx+i];
      for(int r=nr;r<XR;r++) for(int i=0;i<nx;i++) b[(i*NS4+si)*XR+r]=0; }
    for(int si=0;si<NS4;si++){int s=subs[si]; for(int r=0;r<XR;r++) b[si*XR+r]= INV? b[si*XR+r]*idx[s] : b[si*XR+r]/dx[s];}
    for(int i=1;i<nx;i++) for(int si=0;si<NS4;si++){ int s=subs[si]; const double k=c1[s], d=dx[i*ns+s], id=idx[i*ns+s];
      double* c=b+(i*NS4+si)*XR; const double* q=c-NS4*XR;
      #pragma omp simd
      for(int r=0;r<XR;r++) c[r]= INV? (c[r]+k*q[r])*id : (c[r]+k*q[r])/d; }
    for(int i=nx-2;i>=0;i--) for(int si=0;si<NS4;si++){ int s=subs[si]; const double cc=cx[i*ns+s];
      double* c=b+(i*NS4+si)*XR; const double* q=c+NS4*XR;
      #pragma omp simd
      for(int r=0;r<XR;r++) c[r]-=cc*q[r]; }
    for(int si=0;si<NS4;si++){ int s=subs[si]; double* pl=p+s*nv+j0*nx;
      for(int r=0;r<nr;r++) for(int i=0;i<nx;i++) pl[r*nx+i]=b[(i*NS4+si)*XR+r]; } }
}
// ---- y sweeps
template<int BW> static void y_blk(double* __restrict__ p){
  for(int i0=0;i0<nx;i0+=BW){ int bw= i0+BW<=nx?BW:nx-i0;
    for(int s:subs){ double* col=p+s*nv+i0; const double k=c1[s]; const double i0d=1.0/dy[s];
      for(int b=0;b<bw;b++) col[b]*=i0d;
      for(int j=1;j<ny;j++){ const double id=1.0/dy[j*ns+s]; double* c=col+j*nx; const double* q=c-nx;
        #pragma omp simd
        for(int b=0;b<bw;b++) c[b]=(c[b]+k*q[b])*id; } }
    for(int s:subs){ double* col=p+s*nv+i0;
      for(int j=ny-2;j>=0;j--){ const double cc=cy[j*ns+s]; double* c=col+j*nx; const double* q=c+nx;
        #pragma omp simd
        for(int b=0;b<bw;b++) c[b]-=cc*q[b]; } } }
}
static void xy_sep(double* p){ x_blk<32,false>(p); y_blk<64>(p); }
static void xy_sep_inv(double* p){ x_blk<32,true>(p); y_blk<64>(p); }
static void xy_fused(double* p){ std::vector<int> all=subs; for(int s:all){ subs={s}; x_blk<32,false>(p); y_blk<64>(p);} subs=all; }
typedef void(*F)(double*);
static double bench(F f, V& field, int reps){
  auto t0=std::chrono::steady_clock::now(); for(int k=0;k<reps;k++) f(field.data());
  return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/reps;
}
static double maxrel(const V&a,const V&b){double m=0; for(size_t q=0;q<a.size();q++) m=std::max(m,std::fabs(a[q]-b[q])/(std::fabs(a[q])+1e-300)); return m;}
int main(int argc,char**argv){
  if(argc>1){nx=ny=atoi(argv[1]);} nv=nx*ny; setup(0.01);
  V f0(ns*nv); std::mt19937 g(1); std::uniform_real_distribution<double> u(0,1); for(auto&x:f0)x=u(g);
  struct {const char* n; F f;} xs[]={{"x_old",x_old},{"x_blk8",x_blk<8,false>},{"x_blk16",x_blk<16,false>},{"x_blk32",x_blk<32,false>},
     {"x_blk8_inv",x_blk<8,true>},{"x_blk16_inv",x_blk<16,true>},{"x_all8",x_blk_all<8,false>},{"x_all16",x_blk_all<16,false>},{"x_all8_inv",x_blk_all<8,true>},{"x_all16_inv",x_blk_all<16,true>}},
         ys[]={{"y_blk8",y_blk<8>},{"y_blk16",y_blk<16>},{"y_blk32",y_blk<32>},{"y_blk64",y_blk<64>}};
  { V a=f0,b=f0; for(int k=0;k<50;k++){xy_sep(a.data()); xy_fused(b.data());} printf("fused vs sep maxrel %.1e\n", maxrel(a,b));
    for(int rep=0;rep<2;rep++){ V t=f0; printf("xy_sep   %.2f us\n", bench(xy_sep,t,20000)); t=f0; printf("xy_fused %.2f us\n", bench(xy_fused,t,20000)); t=f0; printf("xy_sep_inv %.2f us\n", bench(xy_sep_inv,t,20000)); } }
  V ref=f0; for(int k=0;k<50;k++) x_old(ref.data());
  for(auto&x:xs){ V w=f0; for(int k=0;k<50;k++) x.f(w.data()); double e=maxrel(w,ref); V t=f0; double us=bench(x.f,t,20000); printf("%-12s %7.2f us  maxrel vs old %.1e\n",x.n,us,e);}
  V refy=f0; for(int k=0;k<50;k++) y_blk<8>(refy.data());
  for(auto&y:ys){ V w=f0; for(int k=0;k<50;k++) y.f(w.data()); double e=maxrel(w,refy); V t=f0; double us=bench(y.f,t,20000); printf("%-12s %7.2f us  maxrel vs y_blk8 %.1e\n",y.n,us,e);}
}
