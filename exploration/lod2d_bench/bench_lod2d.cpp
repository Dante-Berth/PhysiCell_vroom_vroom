// Diffusion-only timing of LOD_2D on the env0 grid (63x63, 5 substrates, real D/lambda).
// usage: bench_lod2d STEPS NTHREADS OUTFILE
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <omp.h>
#include "BioFVM/BioFVM.h"
using namespace BioFVM;
int main(int argc, char** argv){
  int steps = argc>1 ? atoi(argv[1]) : 20000;
  int nt = argc>2 ? atoi(argv[2]) : 1;
  const char* out = argc>3 ? argv[3] : nullptr;
  int nx = argc>4 ? atoi(argv[4]) : 63;
  omp_set_num_threads(nt);
  Microenvironment M;
  const char* names[5]={"a","b","drug","tm","cy"};
  double D[5]={3,3,0,2,0.003}, L[5]={0.001,0.001,0.05,0.1,0.01};
  M.set_density(0,names[0],"u");
  for(int s=1;s<5;s++) M.add_density(names[s],"u");
  for(int s=0;s<5;s++){M.diffusion_coefficients[s]=D[s]; M.decay_rates[s]=L[s];}
  M.resize_space(0,nx,0,nx,-0.5,0.5,1.0,1.0,1.0);
  M.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_2D;
  std::mt19937 g(1); std::uniform_real_distribution<double> u(0,1);
  for(unsigned v=0; v<M.number_of_voxels(); v++) for(int s=0;s<5;s++) M.density_vector(v)[s]=u(g);
  for(int k=0;k<200;k++) M.simulate_diffusion_decay(0.01);
  auto t0=std::chrono::steady_clock::now();
  for(int k=0;k<steps;k++) M.simulate_diffusion_decay(0.01);
  double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/steps;
  { auto g0=std::chrono::steady_clock::now(); for(int k=0;k<5000;k++) M.compute_all_gradient_vectors();
    printf("gradients: %.2f us/call\n", std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-g0).count()/5000);
    if(getenv("GRAD_OUT")){ FILE* f=fopen(getenv("GRAD_OUT"),"wb"); for(unsigned v=0; v<M.number_of_voxels(); v++) for(int s=0;s<5;s++) fwrite(M.gradient_vector((int)v)[s].data(),8,3,f); fclose(f);} }
  double sum=0; for(unsigned v=0; v<M.number_of_voxels(); v++) for(int s=0;s<5;s++) sum+=M.density_vector(v)[s];
  printf("nx=%d threads=%d  %.2f us/step  checksum %.17g\n", nx, nt, us, sum);
  if(out){ FILE* f=fopen(out,"wb"); for(unsigned v=0; v<M.number_of_voxels(); v++) fwrite(M.density_vector(v).data(),8,5,f); fclose(f);}
}
