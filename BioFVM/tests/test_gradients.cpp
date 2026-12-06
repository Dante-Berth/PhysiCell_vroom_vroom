// Lazy gradients: every value read after compute_all_gradient_vectors() must equal the
// centred difference (one-sided at the edges) of the field at that call, even after the
// field has moved on and when many threads read the same voxels. Compared to 1e-12
// relative: the expected values here may round differently under -mfpmath=both (x87);
// bit-identity of the solver path is checked by comparing whole-run outputs.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <omp.h>
#include "BioFVM/BioFVM.h"
using namespace BioFVM;

namespace {

std::vector<double> expected_gradients( Microenvironment& M, int nx, int ny, int nz, double h )
{
	const int nq = M.number_of_densities();
	std::vector<double> out( (size_t)nx*ny*nz*nq*3, 0.0 );
	auto at = [&]( int i, int j, int k, int q ) { return M.density_vector( (k*ny + j)*nx + i )[q]; };
	for( int k=0; k<nz; k++ ) for( int j=0; j<ny; j++ ) for( int i=0; i<nx; i++ ) for( int q=0; q<nq; q++ )
	{
		double* g = &out[ ( (size_t)((k*ny + j)*nx + i)*nq + q )*3 ];
		const int im = i>0 ? i-1 : i, ip = i<nx-1 ? i+1 : i;
		const int jm = j>0 ? j-1 : j, jp = j<ny-1 ? j+1 : j;
		const int km = k>0 ? k-1 : k, kp = k<nz-1 ? k+1 : k;
		g[0] = ( at(ip,j,k,q) - at(im,j,k,q) ) * ( ip-im == 2 ? 1.0/(2.0*h) : 1.0/h );
		g[1] = ( at(i,jp,k,q) - at(i,jm,k,q) ) * ( jp-jm == 2 ? 1.0/(2.0*h) : 1.0/h );
		if( nz > 1 ) { g[2] = ( at(i,j,kp,q) - at(i,j,km,q) ) * ( kp-km == 2 ? 1.0/(2.0*h) : 1.0/h ); }
	}
	return out;
}

int check( int nx, int ny, int nz )
{
	const double h = 2.5;
	Microenvironment M;
	M.set_density( 0, "a", "u" );
	M.add_density( "b", "u" );
	M.add_density( "c", "u" );
	for( int q=0; q<3; q++ ) { M.diffusion_coefficients[q] = 1.0 + q; M.decay_rates[q] = 0.01; }
	M.resize_space( 0, nx*h, 0, ny*h, 0, nz*h, h, h, h );
	M.diffusion_decay_solver = nz > 1 ? diffusion_decay_solver__constant_coefficients_LOD_3D
	                                  : diffusion_decay_solver__constant_coefficients_LOD_2D;
	std::mt19937 rng( 7 );
	std::uniform_real_distribution<double> u( 0.0, 1.0 );
	for( unsigned int v=0; v<M.number_of_voxels(); v++ ) for( int q=0; q<3; q++ ) { M.density_vector( v )[q] = u( rng ); }

	int failures = 0;
	for( int epoch=0; epoch<2; epoch++ )
	{
		M.simulate_diffusion_decay( 0.1 );
		M.compute_all_gradient_vectors();
		const std::vector<double> want = expected_gradients( M, nx, ny, nz, h );
		M.simulate_diffusion_decay( 0.1 ); // the field moves on; gradients must not
		Microenvironment C = M; // upstream code copies by value; a copy must read the same gradients
		const int nv = M.number_of_voxels();
		#pragma omp parallel for reduction(+:failures) schedule(dynamic,1)
		for( int r=0; r<4*nv; r++ )
		{
			const int n = r % nv;
			const std::vector<gradient>& gv = ( r / nv ) % 2 ? C.gradient_vector( n ) : M.gradient_vector( n );
			for( int q=0; q<3; q++ ) for( int a=0; a<3; a++ )
			{
				const double w = want[ ( (size_t)n*3 + q )*3 + a ];
				if( !( std::fabs( gv[q][a] - w ) <= 1e-12 * std::fabs( w ) ) ) { failures++; }
			}
		}
	}
	std::printf( "%dx%dx%d: %s (%d mismatches)\n", nx, ny, nz, failures ? "FAIL" : "ok", failures );
	return failures;
}

}

int main()
{
	omp_set_num_threads( 8 );
	const int failures = check( 17, 13, 1 ) + check( 7, 6, 5 );
	std::printf( failures ? "FAIL\n" : "PASS\n" );
	return failures ? 1 : 0;
}
