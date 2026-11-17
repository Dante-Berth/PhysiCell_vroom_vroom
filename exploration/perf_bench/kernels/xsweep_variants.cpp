// standalone x-sweep kernel: production version vs AVX2-transpose variants
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
typedef std::vector<double> V;
static unsigned nx=63, ny=63, ns=5, nv; static std::vector<unsigned> subs={0,1,3,4};
static V dxv, cxv, c1v;
static void setup(double dt){
  double D[5]={3,3,0,2,0.003}, L[5]={0.001,0.001,0.05,0.1,0.01};
  dxv.assign(nx*ns,0); cxv=dxv; c1v.assign(ns,0);
  for(unsigned s=0;s<ns;s++){ double k1=dt*D[s], k2=0.5*dt*L[s], k3=1+2*k1+k2, k3a=1+k1+k2; c1v[s]=k1;
    for(unsigned i=0;i<nx;i++){dxv[i*ns+s]=(i==0||i==nx-1)?k3a:k3; cxv[i*ns+s]=-k1;}
    cxv[s]/=dxv[s]; for(unsigned i=1;i<nx;i++){ dxv[i*ns+s]+=k1*cxv[(i-1)*ns+s]; cxv[i*ns+s]/=dxv[i*ns+s]; } }
}
const unsigned XR=32;
static inline void solve(double* __restrict__ buf, unsigned s){
  const double c1=c1v[s];
  { const double d0=dxv[s];
    #pragma omp simd
    for(unsigned r=0;r<XR;r++) buf[r]/=d0; }
  for(unsigned i=1;i<nx;i++){ const double d=dxv[i*ns+s]; double* __restrict__ cur=buf+i*XR; const double* __restrict__ prv=buf+(i-1)*XR;
    #pragma omp simd
    for(unsigned r=0;r<XR;r++){ cur[r]+=c1*prv[r]; cur[r]/=d; } }
  for(int i=(int)nx-2;i>=0;i--){ const double c=cxv[i*ns+s]; double* __restrict__ cur=buf+i*XR; const double* __restrict__ nxt=buf+(i+1)*XR;
    #pragma omp simd
    for(unsigned r=0;r<XR;r++) cur[r]-=c*nxt[r]; }
}
static V idxv;
static long n_fallback=0;
// forward sweep with correctly rounded FMA division; returns false if a lane left the safe range
static inline bool solve_fast(double* __restrict__ buf, unsigned s){
  const double c1=c1v[s];
  { const double d0=dxv[s];
    #pragma omp simd
    for(unsigned r=0;r<XR;r++) buf[r]/=d0; }
  const __m256d vc1=_mm256_set1_pd(c1), absm=_mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  const __m256i C=_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL);
  const __m256i K=_mm256_set1_epi64x((long long)(0x0370000000000000ULL + 0x7FFFFFFFFFFFFFFFULL)); // bits(2^-968)+C
  __m256i flag=_mm256_setzero_si256();
  for(unsigned i=1;i<nx;i++){
    const __m256d b=_mm256_set1_pd(dxv[i*ns+s]), y=_mm256_set1_pd(idxv[i*ns+s]);
    double* __restrict__ cur=buf+i*XR; const double* __restrict__ prv=buf+(i-1)*XR;
    _Pragma("GCC unroll 8")
    for(unsigned r=0;r<XR;r+=4){
      __m256d n=_mm256_add_pd(_mm256_loadu_pd(cur+r),_mm256_mul_pd(vc1,_mm256_loadu_pd(prv+r)));
      __m256d q=_mm256_mul_pd(n,y);
      __m256d e=_mm256_fmsub_pd(q,b,n); q=_mm256_fnmadd_pd(e,y,q);
      e=_mm256_fmsub_pd(q,b,n); q=_mm256_fnmadd_pd(e,y,q);
      _mm256_storeu_pd(cur+r,q);
      __m256d t=_mm256_and_pd(n,absm);
      flag=_mm256_or_si256(flag,_mm256_cmpgt_epi64(K,_mm256_add_epi64(_mm256_castpd_si256(t),C)));
    } }
  bool bad=!_mm256_testz_si256(flag,flag);
  if(bad) return false;
  for(int i=(int)nx-2;i>=0;i--){ const double c=cxv[i*ns+s]; double* __restrict__ cur=buf+i*XR; const double* __restrict__ nxt=buf+(i+1)*XR;
    #pragma omp simd
    for(unsigned r=0;r<XR;r++) cur[r]-=c*nxt[r]; }
  return true;
}
static inline double gather_ins(double* __restrict__ buf,const double* plane,unsigned nr){
  const __m256d absm=_mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL)); __m256d m0=_mm256_setzero_pd(), m1=m0; double ms=0;
  unsigned r=0;
  for(;r+4<=nr;r+=4){
    const double* r0=plane+(size_t)r*nx; const double* r1=r0+nx; const double* r2=r1+nx; const double* r3=r2+nx;
    unsigned i=0;
    for(;i+2<=nx;i+=2){
      __m256d A=_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(r0+i)),_mm_loadu_pd(r2+i),1);
      __m256d B=_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(r1+i)),_mm_loadu_pd(r3+i),1);
      _mm256_storeu_pd(buf+(i+0)*XR+r,_mm256_unpacklo_pd(A,B));
      _mm256_storeu_pd(buf+(i+1)*XR+r,_mm256_unpackhi_pd(A,B));
      m0=_mm256_max_pd(m0,_mm256_and_pd(A,absm)); m1=_mm256_max_pd(m1,_mm256_and_pd(B,absm));
    }
    for(;i<nx;i++){ buf[i*XR+r]=r0[i]; buf[i*XR+r+1]=r1[i]; buf[i*XR+r+2]=r2[i]; buf[i*XR+r+3]=r3[i];
      ms=std::fmax(ms,std::fmax(std::fmax(std::fabs(r0[i]),std::fabs(r1[i])),std::fmax(std::fabs(r2[i]),std::fabs(r3[i])))); }
  }
  for(;r<nr;r++){ const double* row=plane+(size_t)r*nx; for(unsigned i=0;i<nx;i++){ buf[i*XR+r]=row[i]; ms=std::fmax(ms,std::fabs(row[i])); } }
  for(r=nr;r<XR;r++) for(unsigned i=0;i<nx;i++) buf[i*XR+r]=0.0;
  double t[4]; _mm256_storeu_pd(t,_mm256_max_pd(m0,m1));
  return std::fmax(ms,std::fmax(std::fmax(t[0],t[1]),std::fmax(t[2],t[3])));
}
static inline void scatter_ins(const double* __restrict__ buf,double* plane,unsigned nr){
  unsigned r=0;
  for(;r+4<=nr;r+=4){
    double* r0=plane+(size_t)r*nx; double* r1=r0+nx; double* r2=r1+nx; double* r3=r2+nx;
    unsigned i=0;
    for(;i+2<=nx;i+=2){
      __m256d c0=_mm256_loadu_pd(buf+(i+0)*XR+r), c1=_mm256_loadu_pd(buf+(i+1)*XR+r);
      __m256d lo=_mm256_unpacklo_pd(c0,c1), hi=_mm256_unpackhi_pd(c0,c1);
      _mm_storeu_pd(r0+i,_mm256_castpd256_pd128(lo)); _mm_storeu_pd(r2+i,_mm256_extractf128_pd(lo,1));
      _mm_storeu_pd(r1+i,_mm256_castpd256_pd128(hi)); _mm_storeu_pd(r3+i,_mm256_extractf128_pd(hi,1));
    }
    for(;i<nx;i++){ r0[i]=buf[i*XR+r]; r1[i]=buf[i*XR+r+1]; r2[i]=buf[i*XR+r+2]; r3[i]=buf[i*XR+r+3]; }
  }
  for(;r<nr;r++){ double* row=plane+(size_t)r*nx; for(unsigned i=0;i<nx;i++) row[i]=buf[i*XR+r]; }
}
// MODE 0 = production (scalar transposes, division); 2 = insert transposes; 3 = insert transposes + FMA division
template<int MODE>
static void xsweep(double* __restrict__ soa, int what){
  static V bs(nx*XR); double* __restrict__ buf=bs.data();
  const unsigned nrb=(ny+XR-1)/XR;
  for(unsigned t=0;t<nrb*subs.size();t++){
    const unsigned jb=t/subs.size(), s=subs[t%subs.size()], jlo=jb*XR, nr=(jlo+XR<ny)?XR:ny-jlo;
    double* __restrict__ plane=soa+(size_t)s*nv+(size_t)jlo*nx;
    if(MODE==0){
      for(unsigned r=0;r<nr;r++){ const double* row=plane+(size_t)r*nx; for(unsigned i=0;i<nx;i++) buf[i*XR+r]=row[i]; }
      for(unsigned r=nr;r<XR;r++) for(unsigned i=0;i<nx;i++) buf[i*XR+r]=0.0;
    } double mx=0; if(MODE!=0) mx=gather_ins(buf,plane,nr);
    if(what&1){
      if(MODE==3){ if(!(mx<=0x1p990/(1.0+c1v[s])) || !solve_fast(buf,s)){ n_fallback++; gather_ins(buf,plane,nr); solve(buf,s);} }
      else solve(buf,s);
    }
    if(MODE==0){
      for(unsigned r=0;r<nr;r++){ double* row=plane+(size_t)r*nx; for(unsigned i=0;i<nx;i++) row[i]=buf[i*XR+r]; }
    } else scatter_ins(buf,plane,nr);
  }
}

// MODE 4: transposes fused into the sweeps. Forward: two columns per step come from
// 128-bit row loads + insert/unpack, the chain value stays in a register; results go to
// buf (needed by the back substitution). Backward: chain in a register, results are
// transposed back and stored straight to the rows. Same per-element operations/order.
static double zrow[4096], sink[4096];
static void xsweep_fused(double* __restrict__ soa){
  static V bs(nx*XR); double* __restrict__ buf=bs.data();
  const unsigned nrb=(ny+XR-1)/XR, NG=XR/4;
  for(unsigned t=0;t<nrb*subs.size();t++){
    const unsigned jb=t/subs.size(), s=subs[t%subs.size()], jlo=jb*XR, nr=(jlo+XR<ny)?XR:ny-jlo;
    double* plane=soa+(size_t)s*nv+(size_t)jlo*nx;
    const double* rp[XR]; double* wp[XR];
    for(unsigned r=0;r<XR;r++){ rp[r]= r<nr? plane+(size_t)r*nx : zrow; wp[r]= r<nr? plane+(size_t)r*nx : sink; }
    const __m256d vc1=_mm256_set1_pd(c1v[s]);
    __m256d prv[NG];
    // columns 0,1
    { const __m256d d0=_mm256_set1_pd(dxv[s]), d1=_mm256_set1_pd(dxv[ns+s]);
      _Pragma("GCC unroll 8")
      for(unsigned g=0;g<NG;g++){ const double* const* R=rp+4*g;
        __m256d A=_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(R[0])),_mm_loadu_pd(R[2]),1);
        __m256d B=_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(R[1])),_mm_loadu_pd(R[3]),1);
        __m256d q0=_mm256_div_pd(_mm256_unpacklo_pd(A,B),d0);
        __m256d q1=_mm256_div_pd(_mm256_add_pd(_mm256_unpackhi_pd(A,B),_mm256_mul_pd(vc1,q0)),d1);
        _mm256_storeu_pd(buf+0*XR+4*g,q0); _mm256_storeu_pd(buf+1*XR+4*g,q1); prv[g]=q1; } }
    unsigned i=2;
    for(;i+1<nx;i+=2){
      const __m256d da=_mm256_set1_pd(dxv[i*ns+s]), db=_mm256_set1_pd(dxv[(i+1)*ns+s]);
      _Pragma("GCC unroll 8")
      for(unsigned g=0;g<NG;g++){ const double* const* R=rp+4*g;
        __m256d A=_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(R[0]+i)),_mm_loadu_pd(R[2]+i),1);
        __m256d B=_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(R[1]+i)),_mm_loadu_pd(R[3]+i),1);
        __m256d qa=_mm256_div_pd(_mm256_add_pd(_mm256_unpacklo_pd(A,B),_mm256_mul_pd(vc1,prv[g])),da);
        __m256d qb=_mm256_div_pd(_mm256_add_pd(_mm256_unpackhi_pd(A,B),_mm256_mul_pd(vc1,qa)),db);
        _mm256_storeu_pd(buf+i*XR+4*g,qa); _mm256_storeu_pd(buf+(i+1)*XR+4*g,qb); prv[g]=qb; } }
    if(i<nx){ const __m256d da=_mm256_set1_pd(dxv[i*ns+s]);
      for(unsigned g=0;g<NG;g++){ const double* const* R=rp+4*g;
        __m256d c=_mm256_set_pd(R[3][i],R[2][i],R[1][i],R[0][i]);
        __m256d qa=_mm256_div_pd(_mm256_add_pd(c,_mm256_mul_pd(vc1,prv[g])),da);
        _mm256_storeu_pd(buf+i*XR+4*g,qa); } }
    // back substitution + scatter
    const unsigned top=nx-1; __m256d nxt[NG];
    for(unsigned g=0;g<NG;g++) nxt[g]=_mm256_loadu_pd(buf+top*XR+4*g);
    int hi=(int)top; // pairs (hi-1,hi): value at hi is final (nxt), compute hi-1, then store both
    while(hi>=1){
      const __m256d ca=_mm256_set1_pd(cxv[(hi-1)*ns+s]);
      const __m256d cb= hi>=2 ? _mm256_set1_pd(cxv[(hi-2)*ns+s]) : _mm256_setzero_pd();
      _Pragma("GCC unroll 8")
      for(unsigned g=0;g<NG;g++){ double* const* W=wp+4*g;
        __m256d vh=nxt[g];
        __m256d vl=_mm256_sub_pd(_mm256_loadu_pd(buf+(hi-1)*XR+4*g),_mm256_mul_pd(ca,vh));
        __m256d lo=_mm256_unpacklo_pd(vl,vh), hh=_mm256_unpackhi_pd(vl,vh);
        _mm_storeu_pd(W[0]+hi-1,_mm256_castpd256_pd128(lo)); _mm_storeu_pd(W[2]+hi-1,_mm256_extractf128_pd(lo,1));
        _mm_storeu_pd(W[1]+hi-1,_mm256_castpd256_pd128(hh)); _mm_storeu_pd(W[3]+hi-1,_mm256_extractf128_pd(hh,1));
        nxt[g] = hi>=2 ? _mm256_sub_pd(_mm256_loadu_pd(buf+(hi-2)*XR+4*g),_mm256_mul_pd(cb,vl)) : vl; }
      hi-=2;
    }
    if(hi==0){ for(unsigned g=0;g<NG;g++){ double v[4]; _mm256_storeu_pd(v,nxt[g]); for(int l=0;l<4;l++) wp[4*g+l][0]=v[l]; } }
  }
}
template<class F> double tm(F f,int reps){ double best=1e9; for(int k=0;k<7;k++){ auto t0=std::chrono::steady_clock::now(); for(int q=0;q<reps;q++) f(); double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/reps; if(us<best)best=us;} return best; }
int main(int argc,char**argv){
  if(argc>2){nx=atoi(argv[1]); ny=atoi(argv[2]);} nv=nx*ny; setup(argc>3?atof(argv[3]):0.01);
  idxv.resize(dxv.size()); for(size_t q=0;q<dxv.size();q++) idxv[q]=1.0/dxv[q];
  std::mt19937_64 g(1); std::uniform_real_distribution<double> u(0,40);
  // test fields: (A) uniform [0,40]; (B) zeros with a few point sources -> geometric tails down to subnormal;
  // (C) log-uniform magnitudes 1e-320..1e10 with random zeros
  for(int test=0;test<3;test++){
    V f0(ns*nv,0.0);
    if(test==0) for(auto&x:f0) x=u(g);
    if(test==1) for(int k=0;k<6;k++) f0[g()%f0.size()]=u(g)*1e3;
    if(test==2) for(auto&x:f0){ double e=-320+330*u(g)/40; x=(g()%4==0)?0.0:std::pow(10.0,e); }
    V a=f0,b=f0,c=f0,e=f0; n_fallback=0;
    for(int k=0;k<300;k++){ xsweep<0>(a.data(),1); xsweep<2>(b.data(),1); xsweep<3>(c.data(),1); xsweep_fused(e.data());
      // transpose the role of axes cheaply: perturb with a tiny decay so values keep moving
    }
    printf("%ux%u test %d bitwise: ins %s  ins+fma %s %s  fallback blocks %ld / %ld\n", nx, ny, test,
      memcmp(a.data(),b.data(),a.size()*8)==0?"yes":"NO", memcmp(a.data(),c.data(),a.size()*8)==0?"yes":"NO", memcmp(a.data(),e.data(),a.size()*8)==0?"fused yes":"fused NO",
      n_fallback, 300L*((ny+XR-1)/XR)*(long)subs.size());
  }
  V w(ns*nv); for(auto&x:w) x=u(g); int R=2000; n_fallback=0;
  printf("full x-sweep   prod %.2f  ins %.2f  ins+fma %.2f us\n", tm([&]{xsweep<0>(w.data(),1);},R), tm([&]{xsweep<2>(w.data(),1);},R), tm([&]{xsweep<3>(w.data(),1);},R)); printf("timing fallbacks %ld   fused %.2f us\n",n_fallback, tm([&]{xsweep_fused(w.data());},R));
}
