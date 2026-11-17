/*
 * BioFVM_diffusion_spectral.cpp
 *
 * Exact (spectral / exponential) diffusion-decay step for 2D regular meshes with
 * zero-flux walls. Drop-in alternative to diffusion_decay_solver__constant_coefficients_LOD_2D.
 *
 * Math: for  d(rho)/dt = D * Lap(rho) - lambda * rho   with the finite-volume Neumann
 * Laplacian that BioFVM uses, the orthonormal DCT-II diagonalises Lap with eigenvalues
 *     -(2 - 2cos(pi kx/nx))/dx^2 - (2 - 2cos(pi ky/ny))/dy^2 .
 * One step of ANY length dt is therefore
 *     rho_hat <- exp(-(D*kappa_k + lambda) * dt) * rho_hat,
 * with no time-discretisation error (LOD is only first-order in time) and exact mass
 * conservation (up to decay). Cell secretion/uptake stay in BioFVM's separate
 * simulate_cell_sources_and_sinks(); the cost/accuracy trade-off is the length of the
 * diffusion step you choose (dt_diffusion), since the sources are Lie-split at that step.
 *
 * Limitations (falls back to LOD_2D when violated):
 *   - 2D only (nz == 1), regular mesh
 *   - no active Dirichlet conditions (zero-flux walls only)
 *
 * Because exp(-(D*(kx+ky)+lambda)*dt) factorises over the axes, the step is two dense matmuls:
 *     R <- Gy * R * Gx ,  Gx = C^T diag(exp(-D*dt*kx)) C  (nx*nx, symmetric),
 *     Gy likewise (and carries exp(-lambda*dt)). G is rebuilt only when dt or D/lambda change.
 * That is O(n^3) per substrate per step but needs no FFT library; with a step of 1 min
 * it replaces 100 LOD substeps of 0.01 min.
 *
 * Selected at run time with environment variable BIOFVM_SOLVER=spectral
 * (see initialize_microenvironment); the original solver is untouched and remains the default.
 */

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "BioFVM_microenvironment.h"
#include "BioFVM_solvers.h"
#include "BioFVM_diffusion_spectral.h"

namespace BioFVM {

namespace {

struct SpectralCache
{
	Microenvironment* owner = nullptr;
	unsigned int nx = 0, ny = 0, ns = 0;
	double dt = -1.0;
	bool dirichlet_active = false;
	std::vector<double> Cx; // nx*nx, row k = k-th cosine mode
	std::vector<double> Cy; // ny*ny
	std::vector<double> kx, ky; // Laplacian eigenvalue magnitudes
	std::vector<std::vector<double>> Gx; // per substrate: nx*nx merged operator (empty if D == 0)
	std::vector<std::vector<double>> Gy; // per substrate: ny*ny, includes exp(-lambda dt)
	std::vector<double> pointwise;      // per substrate: exp(-lambda dt) for D == 0
	std::vector<char> diffuses;
	std::vector<double> D_seen, lam_seen; // detect changed coefficients (e.g. a new Microenvironment at the same address)
	double dx_seen = 0, dy_seen = 0;
};

void build_dct( std::vector<double>& C, unsigned int n )
{
	C.assign( (size_t)n*n, 0.0 );
	const double pi = std::acos( -1.0 );
	for( unsigned int k=0; k<n; k++ )
	{
		const double scale = ( k == 0 ) ? std::sqrt( 1.0/n ) : std::sqrt( 2.0/n );
		for( unsigned int i=0; i<n; i++ )
			C[(size_t)k*n+i] = scale * std::cos( pi * k * ( i + 0.5 ) / n );
	}
}

// out(ny x nx) = A(ny x ny) * B(ny x nx)   [row-major]
void matmul_left( const double* A, const double* B, double* out, unsigned int ny, unsigned int nx )
{
	for( unsigned int j=0; j<ny; j++ )
	{
		double* o = out + (size_t)j*nx;
		for( unsigned int i=0; i<nx; i++ ) o[i] = 0.0;
		for( unsigned int m=0; m<ny; m++ )
		{
			const double a = A[(size_t)j*ny+m];
			const double* b = B + (size_t)m*nx;
			#pragma omp simd
			for( unsigned int i=0; i<nx; i++ ) o[i] += a*b[i];
		}
	}
}

// out(ny x nx) = B(ny x nx) * Cx   :  out[j,i] = sum_k B[j,k]*Cx[k,i]
void matmul_right( const double* B, const double* Cx, double* out, unsigned int ny, unsigned int nx )
{
	for( unsigned int j=0; j<ny; j++ )
	{
		double* o = out + (size_t)j*nx;
		for( unsigned int i=0; i<nx; i++ ) o[i] = 0.0;
		for( unsigned int k=0; k<nx; k++ )
		{
			const double b = B[(size_t)j*nx+k];
			const double* c = Cx + (size_t)k*nx;
			#pragma omp simd
			for( unsigned int i=0; i<nx; i++ ) o[i] += b*c[i];
		}
	}
}

// G[i,l] = scale * sum_k C[k,i] * exp(-Ddt*kappa_k) * C[k,l]
void build_operator( std::vector<double>& G, const std::vector<double>& C, const std::vector<double>& kappa,
	double Ddt, double scale, unsigned int n )
{
	std::vector<double> w( n );
	for( unsigned int k=0; k<n; k++ ) w[k] = scale * std::exp( -Ddt*kappa[k] );
	for( unsigned int k=0; k<n; k++ )
		for( unsigned int i=0; i<n; i++ )
		{
			const double a = w[k]*C[(size_t)k*n+i];
			double* g = &G[(size_t)i*n];
			const double* ck = &C[(size_t)k*n];
			#pragma omp simd
			for( unsigned int l=0; l<n; l++ ) g[l] += a*ck[l];
		}
}

} // anonymous namespace

void diffusion_decay_solver__constant_coefficients_spectral_2D( Microenvironment& M, double dt )
{
	static SpectralCache c;

	const unsigned int nx = M.mesh.x_coordinates.size();
	const unsigned int ny = M.mesh.y_coordinates.size();
	const unsigned int ns = M.number_of_densities();
	const unsigned int nv = nx*ny;

	const bool rebuild_geometry = ( c.owner != &M || c.nx != nx || c.ny != ny || c.ns != ns
		|| c.dx_seen != M.mesh.dx || c.dy_seen != M.mesh.dy );
	if( rebuild_geometry )
	{
		c.dx_seen = M.mesh.dx; c.dy_seen = M.mesh.dy;
		c.owner = &M; c.nx = nx; c.ny = ny; c.ns = ns; c.dt = -1.0;
		build_dct( c.Cx, nx );
		build_dct( c.Cy, ny );
		c.kx.assign( nx, 0.0 ); c.ky.assign( ny, 0.0 );
		const double pi = std::acos( -1.0 );
		for( unsigned int k=0; k<nx; k++ ) c.kx[k] = ( 2.0 - 2.0*std::cos( pi*k/nx ) ) / ( M.mesh.dx*M.mesh.dx );
		for( unsigned int k=0; k<ny; k++ ) c.ky[k] = ( 2.0 - 2.0*std::cos( pi*k/ny ) ) / ( M.mesh.dy*M.mesh.dy );

		// any active Dirichlet condition -> this solver is not valid, use LOD (checked once)
		c.dirichlet_active = false;
		for( unsigned int s=0; s<ns && !c.dirichlet_active; s++ )
			if( M.dirichlet_activation_vector[s] ) c.dirichlet_active = true;
		for( unsigned int v=0; v<M.dirichlet_activation_vectors.size() && !c.dirichlet_active; v++ )
			for( unsigned int s=0; s<M.dirichlet_activation_vectors[v].size(); s++ )
				if( M.dirichlet_activation_vectors[v][s] ) { c.dirichlet_active = true; break; }

		std::cout << std::endl << "Using method " << __FUNCTION__ << " (exact DCT/exponential step, 2D, zero-flux)"
			<< ( c.dirichlet_active ? " -- Dirichlet active: falling back to LOD_2D" : "" ) << " ... " << std::endl << std::endl;
	}

	if( c.dirichlet_active || M.mesh.regular_mesh == false || M.mesh.z_coordinates.size() != 1 )
	{
		diffusion_decay_solver__constant_coefficients_LOD_2D( M, dt );
		return;
	}

	const bool coeffs_changed = ( c.D_seen != M.diffusion_coefficients || c.lam_seen != M.decay_rates );
	if( rebuild_geometry || coeffs_changed || dt != c.dt )
	{
		c.dt = dt;
		c.D_seen = M.diffusion_coefficients; c.lam_seen = M.decay_rates;
		c.Gx.assign( ns, std::vector<double>() );
		c.Gy.assign( ns, std::vector<double>() );
		c.pointwise.assign( ns, 1.0 );
		c.diffuses.assign( ns, 0 );
		for( unsigned int s=0; s<ns; s++ )
		{
			const double D = M.diffusion_coefficients[s];
			const double lam = M.decay_rates[s];
			if( D == 0.0 )
			{ c.pointwise[s] = std::exp( -lam*dt ); continue; }
			c.diffuses[s] = 1;
			c.Gx[s].assign( (size_t)nx*nx, 0.0 );
			c.Gy[s].assign( (size_t)ny*ny, 0.0 );
			build_operator( c.Gx[s], c.Cx, c.kx, D*dt, 1.0, nx );
			build_operator( c.Gy[s], c.Cy, c.ky, D*dt, std::exp( -lam*dt ), ny );
		}
	}

	double* soa = M.soa_p; // layout [substrate*nv + voxel], voxel = i + j*nx

	#pragma omp parallel
	{
		std::vector<double> t1( nv );
		#pragma omp for
		for( int s=0; s<(int)ns; s++ )
		{
			double* r = soa + (size_t)s*nv;
			if( !c.diffuses[s] )
			{
				const double f = c.pointwise[s];
				for( unsigned int v=0; v<nv; v++ ) r[v] *= f;
				continue;
			}
			// R <- Gy * R * Gx
			matmul_right( r, c.Gx[s].data(), t1.data(), ny, nx );
			matmul_left( c.Gy[s].data(), t1.data(), r, ny, nx );
		}
	}
}

bool spectral_solver_requested( void )
{
	const char* env = std::getenv( "BIOFVM_SOLVER" );
	return env != nullptr && std::string( env ) == "spectral";
}

} // namespace BioFVM
