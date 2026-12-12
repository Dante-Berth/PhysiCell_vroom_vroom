/*
 * BioFVM_diffusion_cn_adi.cpp
 *
 * Peaceman-Rachford ADI step for d(rho)/dt = (Ax + Ay) rho on a 2D regular mesh, with
 * Ax = D*Lap_x - lambda/2 and Ay = D*Lap_y - lambda/2 (BioFVM's zero-flux finite-volume Laplacian):
 *     (I - dt/2 Ax) rho*  = (I + dt/2 Ay) rho^n        x implicit, y explicit
 *     (I - dt/2 Ay) rho^n+1 = (I + dt/2 Ax) rho*        y implicit, x explicit
 * Ax and Ay commute here (constant coefficients, rectangle), so this is Crank-Nicolson in each
 * direction: second order in time and unconditionally stable, where LOD_2D (implicit Euler per
 * direction) is first order. It is not L-stable: modes with D*dt*k/2 > 1 change sign each step,
 * so very large dt can overshoot near point sources (no overshoot found at dt <= 0.1 on the
 * physigym grid, exploration/second_order/test_second_order.py).
 * Pair it with BIOFVM_CELL_STEP=exp_strang: with the default Lie-split cell step the total stays
 * first order.
 *
 * Dirichlet nodes are imposed before the step, between the half steps and after it, as LOD_2D does
 * around its sweeps. That overwrite breaks the cancellation between the explicit and implicit halves:
 * with a Dirichlet wall the step diverges for D*dt/dx^2 > ~5.5 (measured: D = 30, dx = 1, stable at
 * dt 0.18 over 1440 min, divergent at 0.19). Without Dirichlet nodes it stays stable, but overshoots
 * after a sharp change (min -4.4 for a wall value 1 at D*dt/dx^2 = 15). So the solver falls back to
 * LOD_2D, with one warning, when any substrate has D*dt/dx^2 > CN_ADI_MAX_R (4). D == 0 substrates get the Crank-Nicolson decay factor (1 - lambda dt/2)/(1 + lambda dt/2).
 * Falls back to LOD_2D for a non-regular or 3D mesh.
 *
 * Layout: soa_p[s*nv + i + j*nx]. Every tridiagonal solve runs along the slow axis of a buffer,
 * so the inner loop is contiguous and vectorises; the x solve works on a transposed copy.
 * Selected with BIOFVM_SOLVER=cn_adi (initialize_microenvironment); LOD_2D stays the default.
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "BioFVM_microenvironment.h"
#include "BioFVM_solvers.h"
#include "BioFVM_diffusion_cn_adi.h"

namespace BioFVM {

namespace {

// Constant tridiagonal system along one axis of length n: diagonal 1 + 2a + b (1 + a + b at both
// ends, zero flux), off-diagonals -a. Thomas coefficients are precomputed once per (dt, D, lambda).
struct Axis
{
	double a = 0.0, b = 0.0;
	std::vector<double> cp, inv_m;  // c'_k and 1/m_k of the forward sweep
	void build( unsigned int n, double a_in, double b_in )
	{
		a = a_in; b = b_in;
		cp.assign( n, 0.0 ); inv_m.assign( n, 0.0 );
		for( unsigned int k = 0; k < n; k++ )
		{
			const double d = 1.0 + b + ( ( k == 0 || k == n - 1 ) ? a : 2.0 * a );
			const double m = d + ( k > 0 ? a * cp[k - 1] : 0.0 );
			inv_m[k] = 1.0 / m;
			cp[k] = -a / m;
		}
	}
};

constexpr double CN_ADI_MAX_R = 4.0;  // largest D*dt/dx^2 accepted; see the header comment

struct Cache
{
	bool fallback = false;
	Microenvironment* owner = nullptr;
	unsigned int nx = 0, ny = 0, ns = 0;
	double dt = -1.0, dx = 0.0, dy = 0.0;
	std::vector<double> D_seen, lam_seen;
	std::vector<Axis> ax, ay;          // per substrate
	std::vector<double> pointwise;     // per substrate, D == 0
	std::vector<char> diffuses;
};

// dst = (I + dt/2 A) src along the slow axis (rows of length nf, ns_ rows): (1 - b) src + a * (2nd difference).
void explicit_slow( const double* src, double* dst, unsigned int nslow, unsigned int nf, double a, double b )
{
	const double c0 = 1.0 - b;
	for( unsigned int k = 0; k < nslow; k++ )
	{
		const double* s = src + (size_t)k * nf;
		const double* sm = ( k > 0 ) ? s - nf : s;              // zero flux: missing neighbour = self
		const double* sp = ( k + 1 < nslow ) ? s + nf : s;
		double* o = dst + (size_t)k * nf;
		#pragma omp simd
		for( unsigned int i = 0; i < nf; i++ )
			o[i] = c0 * s[i] + a * ( ( sp[i] - s[i] ) + ( sm[i] - s[i] ) );
	}
}

// dst = (I + dt/2 A) src along the fast axis (within each row of length nf).
void explicit_fast( const double* src, double* dst, unsigned int nslow, unsigned int nf, double a, double b )
{
	const double c0 = 1.0 - b;
	for( unsigned int k = 0; k < nslow; k++ )
	{
		const double* s = src + (size_t)k * nf;
		double* o = dst + (size_t)k * nf;
		if( nf == 1 ) { o[0] = c0 * s[0]; continue; }
		o[0] = c0 * s[0] + a * ( s[1] - s[0] );
		#pragma omp simd
		for( unsigned int i = 1; i < nf - 1; i++ )
			o[i] = c0 * s[i] + a * ( ( s[i + 1] - s[i] ) + ( s[i - 1] - s[i] ) );
		o[nf - 1] = c0 * s[nf - 1] + a * ( s[nf - 2] - s[nf - 1] );
	}
}

// solve (I - dt/2 A) x = r along the slow axis, in place.
void solve_slow( double* r, unsigned int nslow, unsigned int nf, const Axis& A )
{
	const double a = A.a;
	{
		const double im = A.inv_m[0];
		#pragma omp simd
		for( unsigned int i = 0; i < nf; i++ ) r[i] *= im;
	}
	for( unsigned int k = 1; k < nslow; k++ )
	{
		double* row = r + (size_t)k * nf;
		const double* prev = row - nf;
		const double im = A.inv_m[k];
		#pragma omp simd
		for( unsigned int i = 0; i < nf; i++ ) row[i] = ( row[i] + a * prev[i] ) * im;
	}
	for( int k = (int)nslow - 2; k >= 0; k-- )
	{
		double* row = r + (size_t)k * nf;
		const double* next = row + nf;
		const double c = A.cp[k];
		#pragma omp simd
		for( unsigned int i = 0; i < nf; i++ ) row[i] -= c * next[i];
	}
}

void transpose( const double* src, double* dst, unsigned int rows, unsigned int cols )
{
	for( unsigned int j = 0; j < rows; j++ )
		for( unsigned int i = 0; i < cols; i++ )
			dst[(size_t)i * rows + j] = src[(size_t)j * cols + i];
}

} // anonymous namespace

void diffusion_decay_solver__constant_coefficients_CN_ADI_2D( Microenvironment& M, double dt )
{
	if( M.mesh.regular_mesh == false || M.mesh.z_coordinates.size() != 1 )
	{
		diffusion_decay_solver__constant_coefficients_LOD_2D( M, dt );
		return;
	}
	static Cache c;
	const unsigned int nx = M.mesh.x_coordinates.size();
	const unsigned int ny = M.mesh.y_coordinates.size();
	const unsigned int ns = M.number_of_densities();
	const unsigned int nv = nx * ny;
	if( c.owner != &M || c.nx != nx || c.ny != ny || c.ns != ns || c.dt != dt || c.dx != M.mesh.dx || c.dy != M.mesh.dy
		|| c.D_seen != M.diffusion_coefficients || c.lam_seen != M.decay_rates )
	{
		if( c.owner == nullptr )
		{ std::cout << std::endl << "Using method " << __FUNCTION__ << " (Peaceman-Rachford ADI, Crank-Nicolson per direction) ... " << std::endl << std::endl; }
		c.owner = &M; c.nx = nx; c.ny = ny; c.ns = ns; c.dt = dt; c.dx = M.mesh.dx; c.dy = M.mesh.dy;
		c.D_seen = M.diffusion_coefficients; c.lam_seen = M.decay_rates;
		double r_max = 0.0;
		for( unsigned int s = 0; s < ns; s++ )
		{ r_max = std::fmax( r_max, M.diffusion_coefficients[s] * dt / std::fmin( c.dx * c.dx, c.dy * c.dy ) ); }
		c.fallback = r_max > CN_ADI_MAX_R;
		if( c.fallback )
		{
			std::cerr << "WARNING: " << __FUNCTION__ << ": max D*dt/dx^2 = " << r_max << " > " << CN_ADI_MAX_R
				<< " (unstable with Dirichlet nodes); using LOD_2D for this dt" << std::endl;
		}
		c.ax.assign( ns, Axis() ); c.ay.assign( ns, Axis() );
		c.pointwise.assign( ns, 1.0 ); c.diffuses.assign( ns, 0 );
		for( unsigned int s = 0; s < ns; s++ )
		{
			const double D = M.diffusion_coefficients[s], lam = M.decay_rates[s];
			if( D == 0.0 )
			{
				c.pointwise[s] = ( 1.0 - 0.5 * lam * dt ) / ( 1.0 + 0.5 * lam * dt );
				continue;
			}
			c.diffuses[s] = 1;
			const double b = 0.25 * lam * dt;  // dt/2 * lambda/2
			c.ax[s].build( nx, 0.5 * D * dt / ( c.dx * c.dx ), b );
			c.ay[s].build( ny, 0.5 * D * dt / ( c.dy * c.dy ), b );
		}
	}

	if( c.fallback )
	{
		diffusion_decay_solver__constant_coefficients_LOD_2D( M, dt );
		return;
	}
	double* soa = M.get_soa_p();
	M.apply_dirichlet_conditions();

	// half step 1: y explicit, x implicit (on the transposed field, x slow), result back in soa
	#pragma omp parallel
	{
		std::vector<double> t1( nv ), t2( nv );
		#pragma omp for
		for( int s = 0; s < (int)ns; s++ )
		{
			double* r = soa + (size_t)s * nv;
			if( !c.diffuses[s] ) { continue; }
			explicit_slow( r, t1.data(), ny, nx, c.ay[s].a, c.ay[s].b );
			transpose( t1.data(), t2.data(), ny, nx );   // t2: x slow, y fast
			solve_slow( t2.data(), nx, ny, c.ax[s] );
			transpose( t2.data(), r, nx, ny );
		}
	}
	M.apply_dirichlet_conditions();

	// half step 2: x explicit (along rows), y implicit; D == 0 substrates get the full-step factor
	#pragma omp parallel
	{
		std::vector<double> t1( nv );
		#pragma omp for
		for( int s = 0; s < (int)ns; s++ )
		{
			double* r = soa + (size_t)s * nv;
			if( !c.diffuses[s] )
			{
				const double f = c.pointwise[s];
				for( unsigned int v = 0; v < nv; v++ ) { r[v] *= f; }
				continue;
			}
			explicit_fast( r, t1.data(), ny, nx, c.ax[s].a, c.ax[s].b );
			solve_slow( t1.data(), ny, nx, c.ay[s] );
			std::copy( t1.begin(), t1.end(), r );
		}
	}
	M.apply_dirichlet_conditions();
}

bool cn_adi_solver_requested( void )
{
	const char* env = std::getenv( "BIOFVM_SOLVER" );
	return env != nullptr && std::string( env ) == "cn_adi";
}

} // namespace BioFVM
