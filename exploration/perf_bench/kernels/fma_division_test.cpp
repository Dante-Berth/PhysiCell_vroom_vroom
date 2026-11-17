// q = RN(n*y); two residual corrections -> must equal n/d for every n in the safe range
#include <immintrin.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <cmath>
int main(int argc,char**argv){
  std::mt19937_64 g(12345); long N=atol(argv[1]); long bad=0, tot=0;
  // divisors: Thomas denominators for many (D,dt,dx) plus random b in [1,2) and [1,1e3]
  std::vector<double> ds;
  double Ds[]={3,2,0.003,30,1e-4,1000}; double dts[]={0.001,0.01,0.025,0.1,1}; 
  for(double D:Ds) for(double dt:dts){ double k1=D*dt, k3=1+2*k1+dt*0.05, c=-k1/(1+k1+dt*0.05), d=0;
    for(int i=1;i<200;i++){ d=k3+k1*c; c=-k1/d; ds.push_back(d);} }
  for(int k=0;k<2000;k++) ds.push_back(1+ (g()>>11)*0x1p-53);
  for(int k=0;k<2000;k++) ds.push_back(std::ldexp(1+(g()>>11)*0x1p-53, (int)(g()%10)));
  for(double d:ds){ double y=1.0/d; __m256d vb=_mm256_set1_pd(d), vy=_mm256_set1_pd(y);
    for(long k=0;k<N;k+=4){ double n[4],q[4];
      for(int l=0;l<4;l++){ uint64_t m=g(); int e=(int)(m%1960)-960; n[l]=std::ldexp(1+(double)(m>>11)*0x1p-53, e); }
      __m256d vn=_mm256_loadu_pd(n), vq=_mm256_mul_pd(vn,vy);
      __m256d e=_mm256_fmsub_pd(vq,vb,vn); vq=_mm256_fnmadd_pd(e,vy,vq); e=_mm256_fmsub_pd(vq,vb,vn); vq=_mm256_fnmadd_pd(e,vy,vq);
      _mm256_storeu_pd(q,vq);
      for(int l=0;l<4;l++){ volatile double ref=n[l]/d; tot++; if(memcmp(&q[l],(const void*)&ref,8)) { if(bad<5) printf("MISMATCH n=%a d=%a fast=%a ref=%a\n",n[l],d,q[l],(double)ref); bad++; } }
    } }
  // signed zeros
  for(double z: {0.0,-0.0}){ double d=1.37,y=1/d; __m256d vn=_mm256_set1_pd(z),vb=_mm256_set1_pd(d),vy=_mm256_set1_pd(y),vq=_mm256_mul_pd(vn,vy);
    __m256d e=_mm256_fmsub_pd(vq,vb,vn); vq=_mm256_fnmadd_pd(e,vy,vq); e=_mm256_fmsub_pd(vq,vb,vn); vq=_mm256_fnmadd_pd(e,vy,vq);
    double q[4]; _mm256_storeu_pd(q,vq); double r=z/d; printf("zero %g -> %g (ref %g) %s\n",z,q[0],r,memcmp(q,&r,8)?"MISMATCH":"ok"); }
  printf("divisors %zu  tested %ld  mismatches %ld\n", ds.size(), tot, bad);
}
