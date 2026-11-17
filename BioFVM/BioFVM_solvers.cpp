/*
#############################################################################
# If you use BioFVM in your project, please cite BioFVM and the version     #
# number, such as below:                                                    #
#                                                                           #
# We solved the diffusion equations using BioFVM (Version 1.1.7) [1]        #
#                                                                           #
# [1] A. Ghaffarizadeh, S.H. Friedman, and P. Macklin, BioFVM: an efficient #
#    parallelized diffusive transport solver for 3-D biological simulations,#
#    Bioinformatics 32(8): 1256-8, 2016. DOI: 10.1093/bioinformatics/btv730 #
#                                                                           #
#############################################################################
#                                                                           #
# BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)   #
#                                                                           #
# Copyright (c) 2015-2025, Paul Macklin and the BioFVM Project              #
# All rights reserved.                                                      #
#                                                                           #
# Redistribution and use in source and binary forms, with or without        #
# modification, are permitted provided that the following conditions are    #
# met:                                                                      #
#                                                                           #
# 1. Redistributions of source code must retain the above copyright notice, #
# this list of conditions and the following disclaimer.                     #
#                                                                           #
# 2. Redistributions in binary form must reproduce the above copyright      #
# notice, this list of conditions and the following disclaimer in the       #
# documentation and/or other materials provided with the distribution.      #
#                                                                           #
# 3. Neither the name of the copyright holder nor the names of its          #
# contributors may be used to endorse or promote products derived from this #
# software without specific prior written permission.                       #
#                                                                           #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS       #
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED #
# TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A           #
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER #
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,  #
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,       #
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR        #
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF    #
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING      #
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS        #
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.              #
#                                                                           #
#############################################################################
*/

#include "BioFVM_solvers.h"
#include "BioFVM_vector.h"
#include "BioFVM_diffusion_cuda.h"

#include <iostream>
#include <cstdlib>
#include <omp.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace BioFVM {
#ifdef __AVX2__
// defined next to the 2D LOD solver; also used for the 3D x-sweep
static void lod2d_x_block_fused( double* plane, unsigned int nr, unsigned int nx, unsigned int ns,
	unsigned int s, double c1, const double* dxs, const double* cxs, double* __restrict__ buf,
	const double* zrow, double* sink );
#endif
}

namespace BioFVM{

// do I even need this? 
void diffusion_decay_solver__constant_coefficients_explicit( Microenvironment& M, double dt )
{
	static bool precomputations_and_constants_done = false; 
	if( !precomputations_and_constants_done )
	{
		std::cout	<< std::endl << "Using solver: " << __FUNCTION__ << std::endl 
					<< "     (constant diffusion coefficient with explicit stepping, implicit decay) ... " << std::endl << std::endl;  

		if( M.mesh.uniform_mesh == true )
		{
			std::cout << "Uniform mesh detected! Consider switching to a more efficient method, such as " << std::endl  
			<< "     diffusion_decay_solver__constant_coefficients_explicit_uniform_mesh" << std::endl  
			<< std::endl; 
		}

		precomputations_and_constants_done = true; 
	}

	return; 
}

void diffusion_decay_solver__constant_coefficients_explicit_uniform_mesh( Microenvironment& M, double dt )
{
	static bool precomputations_and_constants_done = false; 
	if( !precomputations_and_constants_done )
	{
		std::cout	<< std::endl << "Using solver: " << __FUNCTION__ << std::endl 
					<< "     (constant diffusion coefficient with explicit stepping, implicit decay, uniform mesh) ... " << std::endl << std::endl;  

		if( M.mesh.regular_mesh == false )
		{ std::cout << "Error. This code is only supported for regular meshes." << std::endl; }

		precomputations_and_constants_done = true; 
	}

	return; 
}

void diffusion_decay_solver__constant_coefficients_LOD_3D( Microenvironment& M, double dt )
{
	if( M.mesh.regular_mesh == false || M.mesh.Cartesian_mesh == false )
	{
		std::cout << "Error: This algorithm is written for regular Cartesian meshes. Try: other solvers!" << std::endl << std::endl; 
	return; 
	}

	// define constants and pre-computed quantities 
	
	if( !M.diffusion_solver_setup_done )
	{
		std::cout << std::endl << "Using method " << __FUNCTION__ << " (implicit 3-D LOD with Thomas Algorithm) ... " 
		<< std::endl << std::endl;  
		
		M.thomas_denomx.resize( M.mesh.x_coordinates.size() , M.zero );
		M.thomas_cx.resize( M.mesh.x_coordinates.size() , M.zero );

		M.thomas_denomy.resize( M.mesh.y_coordinates.size() , M.zero );
		M.thomas_cy.resize( M.mesh.y_coordinates.size() , M.zero );
		
		M.thomas_denomz.resize( M.mesh.z_coordinates.size() , M.zero );
		M.thomas_cz.resize( M.mesh.z_coordinates.size() , M.zero );

		M.thomas_i_jump = 1; 
		M.thomas_j_jump = M.mesh.x_coordinates.size(); 
		M.thomas_k_jump = M.thomas_j_jump * M.mesh.y_coordinates.size(); 

		M.thomas_constant1 =  M.diffusion_coefficients; // dt*D/dx^2 
		M.thomas_constant1a = M.zero; // -dt*D/dx^2; 
		M.thomas_constant2 =  M.decay_rates; // (1/3)* dt*lambda 
		M.thomas_constant3 = M.one; // 1 + 2*constant1 + constant2; 
		M.thomas_constant3a = M.one; // 1 + constant1 + constant2; 		
			
		M.thomas_constant1 *= dt; 
		M.thomas_constant1 /= M.mesh.dx; 
		M.thomas_constant1 /= M.mesh.dx; 

		M.thomas_constant1a = M.thomas_constant1; 
		M.thomas_constant1a *= -1.0; 

		M.thomas_constant2 *= dt; 
		M.thomas_constant2 /= 3.0; // for the LOD splitting of the source 

		M.thomas_constant3 += M.thomas_constant1; 
		M.thomas_constant3 += M.thomas_constant1; 
		M.thomas_constant3 += M.thomas_constant2; 

		M.thomas_constant3a += M.thomas_constant1; 
		M.thomas_constant3a += M.thomas_constant2; 

		// Thomas solver coefficients 

		M.thomas_cx.assign( M.mesh.x_coordinates.size() , M.thomas_constant1a ); 
		M.thomas_denomx.assign( M.mesh.x_coordinates.size()  , M.thomas_constant3 ); 
		M.thomas_denomx[0] = M.thomas_constant3a; 
		M.thomas_denomx[ M.mesh.x_coordinates.size()-1 ] = M.thomas_constant3a; 
		if( M.mesh.x_coordinates.size() == 1 )
		{ M.thomas_denomx[0] = M.one; M.thomas_denomx[0] += M.thomas_constant2; } 

		M.thomas_cx[0] /= M.thomas_denomx[0]; 
		for( unsigned int i=1 ; i <= M.mesh.x_coordinates.size()-1 ; i++ )
		{ 
			axpy( &M.thomas_denomx[i] , M.thomas_constant1 , M.thomas_cx[i-1] ); 
			M.thomas_cx[i] /= M.thomas_denomx[i]; // the value at  size-1 is not actually used  
		}

		M.thomas_cy.assign( M.mesh.y_coordinates.size() , M.thomas_constant1a ); 
		M.thomas_denomy.assign( M.mesh.y_coordinates.size()  , M.thomas_constant3 ); 
		M.thomas_denomy[0] = M.thomas_constant3a; 
		M.thomas_denomy[ M.mesh.y_coordinates.size()-1 ] = M.thomas_constant3a; 
		if( M.mesh.y_coordinates.size() == 1 )
		{ M.thomas_denomy[0] = M.one; M.thomas_denomy[0] += M.thomas_constant2; } 

		M.thomas_cy[0] /= M.thomas_denomy[0]; 
		for( unsigned int i=1 ; i <= M.mesh.y_coordinates.size()-1 ; i++ )
		{ 
			axpy( &M.thomas_denomy[i] , M.thomas_constant1 , M.thomas_cy[i-1] ); 
			M.thomas_cy[i] /= M.thomas_denomy[i]; // the value at  size-1 is not actually used  
		}

		M.thomas_cz.assign( M.mesh.z_coordinates.size() , M.thomas_constant1a ); 
		M.thomas_denomz.assign( M.mesh.z_coordinates.size()  , M.thomas_constant3 ); 
		M.thomas_denomz[0] = M.thomas_constant3a; 
		M.thomas_denomz[ M.mesh.z_coordinates.size()-1 ] = M.thomas_constant3a; 
		if( M.mesh.z_coordinates.size() == 1 )
		{ M.thomas_denomz[0] = M.one; M.thomas_denomz[0] += M.thomas_constant2; } 

		M.thomas_cz[0] /= M.thomas_denomz[0]; 
		for( unsigned int i=1 ; i <= M.mesh.z_coordinates.size()-1 ; i++ )
		{ 
			axpy( &M.thomas_denomz[i] , M.thomas_constant1 , M.thomas_cz[i-1] ); 
			M.thomas_cz[i] /= M.thomas_denomz[i]; // the value at  size-1 is not actually used  
		}	

		M.diffusion_solver_setup_done = true; 
	}

	// Precompute raw pointers and sizes for the inlined SoA Thomas passes
	const unsigned int nx = M.mesh.x_coordinates.size();
	const unsigned int ny = M.mesh.y_coordinates.size();
	const unsigned int nz = M.mesh.z_coordinates.size();
	const unsigned int ns = M.number_of_densities();
	const unsigned int nv = nx * ny * nz;
	const int ijump = M.thomas_i_jump;
	const int jjump = M.thomas_j_jump;
	const int kjump = M.thomas_k_jump;
	double* __restrict__ soa = M.soa_p;

	static std::vector<double> denom_x, cx_flat;
	static std::vector<double> denom_y, cy_flat;
	static std::vector<double> denom_z, cz_flat;
	static std::vector<double> c1_flat;
	static std::vector<double> decay_factor3;
	// compact list of substrates that actually diffuse (D>0) — used as inner loop index
	static std::vector<unsigned int> diff_subs3;
	static std::vector<unsigned int> nodiff_subs3;
	static Microenvironment* last_M_3D = nullptr;
	if( denom_x.size() != nx * ns || &M != last_M_3D )
	{
		denom_x.resize( nx * ns ); cx_flat.resize( nx * ns );
		denom_y.resize( ny * ns ); cy_flat.resize( ny * ns );
		denom_z.resize( nz * ns ); cz_flat.resize( nz * ns );
		c1_flat.resize( ns );
		decay_factor3.resize( ns, 1.0 );
		diff_subs3.clear();
		nodiff_subs3.clear();
		for( unsigned int s = 0; s < ns; s++ )
		{
			c1_flat[s] = M.thomas_constant1[s];
			if( M.diffusion_coefficients[s] == 0.0 )
			{
				// 3D LOD: each of 3 half-steps applies factor 1/(1+c2); combined: 1/(1+c2)^3
				const double f = 1.0 + M.thomas_constant2[s];
				decay_factor3[s] = 1.0 / (f * f * f);
				nodiff_subs3.push_back(s);
			}
			else
			{
				diff_subs3.push_back(s);
			}
			for( unsigned int i = 0; i < nx; i++ )
			{ denom_x[i*ns+s] = M.thomas_denomx[i][s]; cx_flat[i*ns+s] = M.thomas_cx[i][s]; }
			for( unsigned int j = 0; j < ny; j++ )
			{ denom_y[j*ns+s] = M.thomas_denomy[j][s]; cy_flat[j*ns+s] = M.thomas_cy[j][s]; }
			for( unsigned int k = 0; k < nz; k++ )
			{ denom_z[k*ns+s] = M.thomas_denomz[k][s]; cz_flat[k*ns+s] = M.thomas_cz[k][s]; }
		}
		last_M_3D = &M;
	}
	const double* __restrict__ dx  = denom_x.data();
	const double* __restrict__ cxf = cx_flat.data();
	const double* __restrict__ dy  = denom_y.data();
	const double* __restrict__ cyf = cy_flat.data();
	const double* __restrict__ dz  = denom_z.data();
	const double* __restrict__ czf = cz_flat.data();
	const double* __restrict__ c1  = c1_flat.data();
	const unsigned int nd3 = diff_subs3.size();   // number of diffusing substrates
	const unsigned int nn3 = nodiff_subs3.size();

	// Vectorized 3D path (2026-11): same per-element arithmetic and order as the
	// line-by-line loops below (kept as the fallback), so the field is bit-identical.
	//  - x: rows (j,k) are consecutive at stride nx, so blocks of 32 rows go through the
	//    fused transpose+Thomas kernel of the 2D solver.
	//  - y and z: lines are independent across contiguous x, so each step of the chain is
	//    one SIMD op over a 64-voxel x-block (16 AVX2 chains) instead of ~4 scalar chains.
	//  - D=0 decay: substrate-outer, contiguous.
	// 63x63x48, 5 substrates, one P-core: see exploration/perf_bench/REPORT.md.
	bool fast3 = ( ijump == 1 && jjump == (int)nx && kjump == (int)(nx*ny) && nx >= 2 );
	static const bool lod3_scalar = []{
		const char* e = std::getenv( "BIOFVM_LOD3D_SCALAR" ); // 1 = old loops (A/B testing)
		return e != nullptr && e[0] == '1';
	}();
	if( lod3_scalar ) { fast3 = false; }
	if( fast3 )
	{
		if( nn3 > 0 )
		{
			#pragma omp parallel for
			for( unsigned int v0=0; v0<nv; v0+=4096 )
			{
				const unsigned int v1 = ( v0 + 4096 < nv ) ? v0 + 4096 : nv;
				for( unsigned int si=0; si<nn3; si++ )
				{
					const unsigned int s = nodiff_subs3[si];
					const double f = decay_factor3[s];
					double* __restrict__ p = soa + (size_t)s*nv;
					#pragma omp simd
					for( unsigned int v=v0; v<v1; v++ ) p[v] *= f;
				}
			}
		}

		// --- x-diffusion ---
		M.apply_dirichlet_conditions();
		{
			const unsigned int XR = 32;
			const unsigned int n_rows = ny*nz;
			const unsigned int n_rblocks = ( n_rows + XR - 1 ) / XR;
			#pragma omp parallel
			{
				static thread_local std::vector<double> buf3, zrow3, sink3;
				if( buf3.size() < (size_t)nx*XR ) { buf3.resize( (size_t)nx*XR ); }
				if( zrow3.size() < nx ) { zrow3.assign( nx, 0.0 ); sink3.resize( nx ); }
				#pragma omp for schedule(static)
				for( unsigned int t=0; t < n_rblocks*nd3; t++ )
				{
					const unsigned int rb = t / nd3;
					const unsigned int s = diff_subs3[ t % nd3 ];
					const unsigned int r_lo = rb * XR;
					const unsigned int nr = ( r_lo + XR < n_rows ) ? XR : n_rows - r_lo;
					double* plane = soa + (size_t)s*nv + (size_t)r_lo*nx;
#ifdef __AVX2__
					lod2d_x_block_fused( plane, nr, nx, ns, s, c1[s], dx, cxf, buf3.data(), zrow3.data(), sink3.data() );
#else
					for( unsigned int r=0; r<nr; r++ )
					{
						double* __restrict__ row = plane + (size_t)r*nx;
						row[0] /= dx[s];
						for( unsigned int i=1; i<nx; i++ ) { row[i] += c1[s]*row[i-1]; row[i] /= dx[i*ns+s]; }
						for( int i=(int)nx-2; i>=0; i-- ) { row[i] -= cxf[i*ns+s]*row[i+1]; }
					}
#endif
				}
			}
		}

		// --- y- and z-diffusion: same kernel, line stride jjump (y) or kjump (z) ---
		const unsigned int BW = 64;
		const unsigned int n_iblocks = ( nx + BW - 1 ) / BW;
		for( int axis = 1; axis <= 2; axis++ )
		{
			M.apply_dirichlet_conditions();
			const unsigned int nl   = ( axis == 1 ) ? ny : nz;            // chain length
			const unsigned int nout = ( axis == 1 ) ? nz : ny;            // other axis
			const size_t lstride    = ( axis == 1 ) ? (size_t)jjump : (size_t)kjump;
			const size_t ostride    = ( axis == 1 ) ? (size_t)kjump : (size_t)jjump;
			const double* __restrict__ dd = ( axis == 1 ) ? dy : dz;
			const double* __restrict__ cc = ( axis == 1 ) ? cyf : czf;
			const unsigned int n_tasks = nout * n_iblocks * nd3;
			#pragma omp parallel for schedule(static)
			for( unsigned int t=0; t < n_tasks; t++ )
			{
				const unsigned int s  = diff_subs3[ t % nd3 ];
				const unsigned int ib = ( t / nd3 ) % n_iblocks;
				const unsigned int o  = t / ( nd3 * n_iblocks );
				const unsigned int i_lo = ib * BW;
				const unsigned int bw = ( i_lo + BW < nx ) ? BW : nx - i_lo;
				const double c1s = c1[s];
				double* __restrict__ col = soa + (size_t)s*nv + (size_t)o*ostride + i_lo;
#ifdef __AVX2__
				// Explicit AVX2 with a masked tail. A compiler-generated scalar tail is not
				// safe here: with the Makefile's -mfpmath=both GCC put the tail division on
				// the x87 unit (80-bit, then rounded to double), which is 1 ulp off now and
				// then. The masked lanes read 0 and are never stored.
				const unsigned int nfull = bw & ~3u;
				const __m256i tmask = _mm256_cmpgt_epi64( _mm256_set1_epi64x( (long long)( bw - nfull ) ),
					_mm256_set_epi64x( 3, 2, 1, 0 ) );
				const __m256d vc1 = _mm256_set1_pd( c1s );
				{
					const __m256d d0 = _mm256_set1_pd( dd[s] );
					for( unsigned int b=0; b<nfull; b+=4 )
					{ _mm256_storeu_pd( col+b, _mm256_div_pd( _mm256_loadu_pd( col+b ), d0 ) ); }
					if( nfull < bw )
					{ _mm256_maskstore_pd( col+nfull, tmask, _mm256_div_pd( _mm256_maskload_pd( col+nfull, tmask ), d0 ) ); }
				}
				for( unsigned int l=1; l<nl; l++ )
				{
					const __m256d d = _mm256_set1_pd( dd[l*ns+s] );
					double* __restrict__ cur = col + (size_t)l*lstride;
					const double* __restrict__ prv = cur - lstride;
					for( unsigned int b=0; b<nfull; b+=4 )
					{ _mm256_storeu_pd( cur+b, _mm256_div_pd( _mm256_add_pd( _mm256_loadu_pd( cur+b ),
						_mm256_mul_pd( vc1, _mm256_loadu_pd( prv+b ) ) ), d ) ); }
					if( nfull < bw )
					{ _mm256_maskstore_pd( cur+nfull, tmask, _mm256_div_pd( _mm256_add_pd( _mm256_maskload_pd( cur+nfull, tmask ),
						_mm256_mul_pd( vc1, _mm256_maskload_pd( prv+nfull, tmask ) ) ), d ) ); }
				}
				for( int l=(int)nl-2; l>=0; l-- )
				{
					const __m256d c = _mm256_set1_pd( cc[l*ns+s] );
					double* __restrict__ cur = col + (size_t)l*lstride;
					const double* __restrict__ nxt = cur + lstride;
					for( unsigned int b=0; b<nfull; b+=4 )
					{ _mm256_storeu_pd( cur+b, _mm256_sub_pd( _mm256_loadu_pd( cur+b ), _mm256_mul_pd( c, _mm256_loadu_pd( nxt+b ) ) ) ); }
					if( nfull < bw )
					{ _mm256_maskstore_pd( cur+nfull, tmask, _mm256_sub_pd( _mm256_maskload_pd( cur+nfull, tmask ),
						_mm256_mul_pd( c, _mm256_maskload_pd( nxt+nfull, tmask ) ) ) ); }
				}
#else
				{
					const double d0 = dd[s];
					#pragma omp simd
					for( unsigned int b=0; b<bw; b++ ) col[b] /= d0;
				}
				for( unsigned int l=1; l<nl; l++ )
				{
					const double d = dd[l*ns+s];
					double* __restrict__ cur = col + (size_t)l*lstride;
					const double* __restrict__ prv = cur - lstride;
					#pragma omp simd
					for( unsigned int b=0; b<bw; b++ ) { cur[b] += c1s*prv[b]; cur[b] /= d; }
				}
				for( int l=(int)nl-2; l>=0; l-- )
				{
					const double c = cc[l*ns+s];
					double* __restrict__ cur = col + (size_t)l*lstride;
					const double* __restrict__ nxt = cur + lstride;
					#pragma omp simd
					for( unsigned int b=0; b<bw; b++ ) cur[b] -= c*nxt[b];
				}
#endif
			}
		}
	}
	else
	{
		// scalar decay for zero-diffusion substrates — one parallel sweep over all voxels
		if( nn3 > 0 )
		{
			#pragma omp parallel for
			for( unsigned int v = 0; v < nv; v++ )
				for( unsigned int si = 0; si < nn3; si++ )
				{
					const unsigned int s = nodiff_subs3[si];
					soa[s*nv + v] *= decay_factor3[s];
				}
		}

		// --- x-diffusion (diffusing substrates only, single parallel region, row-outer) ---
		M.apply_dirichlet_conditions();
		#pragma omp parallel for collapse(2)
		for( unsigned int k = 0; k < nz; k++ )
		{
			for( unsigned int j = 0; j < ny; j++ )
			{
				const int n0 = M.voxel_index(0,j,k);
				for( unsigned int si = 0; si < nd3; si++ )
				{
					const unsigned int s = diff_subs3[si];
					soa[s*nv+n0] /= dx[s];  // dx[0*ns+s] == dx[s]
				}
				for( unsigned int i = 1; i < nx; i++ )
				{
					const int n=n0+i*ijump, nm=n-ijump;
					for( unsigned int si = 0; si < nd3; si++ )
					{
						const unsigned int s = diff_subs3[si];
						soa[s*nv+n] += c1[s]*soa[s*nv+nm]; soa[s*nv+n] /= dx[i*ns+s];
					}
				}
				for( int i=(int)nx-2; i>=0; i-- )
				{
					const int n=n0+i*ijump, np=n+ijump;
					for( unsigned int si = 0; si < nd3; si++ )
					{
						const unsigned int s = diff_subs3[si];
						soa[s*nv+n] -= cxf[i*ns+s]*soa[s*nv+np];
					}
				}
			}
		}

		// --- y-diffusion ---
		M.apply_dirichlet_conditions();
		#pragma omp parallel for collapse(2)
		for( unsigned int k = 0; k < nz; k++ )
		{
			for( unsigned int i = 0; i < nx; i++ )
			{
				const int n0 = M.voxel_index(i,0,k);
				for( unsigned int si = 0; si < nd3; si++ )
				{
					const unsigned int s = diff_subs3[si];
					soa[s*nv+n0] /= dy[s];
				}
				for( unsigned int j = 1; j < ny; j++ )
				{
					const int n=n0+j*jjump, nm=n-jjump;
					for( unsigned int si = 0; si < nd3; si++ )
					{
						const unsigned int s = diff_subs3[si];
						soa[s*nv+n] += c1[s]*soa[s*nv+nm]; soa[s*nv+n] /= dy[j*ns+s];
					}
				}
				for( int j=(int)ny-2; j>=0; j-- )
				{
					const int n=n0+j*jjump, np=n+jjump;
					for( unsigned int si = 0; si < nd3; si++ )
					{
						const unsigned int s = diff_subs3[si];
						soa[s*nv+n] -= cyf[j*ns+s]*soa[s*nv+np];
					}
				}
			}
		}

		// --- z-diffusion ---
		M.apply_dirichlet_conditions();
		#pragma omp parallel for collapse(2)
		for( unsigned int j = 0; j < ny; j++ )
		{
			for( unsigned int i = 0; i < nx; i++ )
			{
				const int n0 = M.voxel_index(i,j,0);
				for( unsigned int si = 0; si < nd3; si++ )
				{
					const unsigned int s = diff_subs3[si];
					soa[s*nv+n0] /= dz[s];
				}
				for( unsigned int k = 1; k < nz; k++ )
				{
					const int n=n0+k*kjump, nm=n-kjump;
					for( unsigned int si = 0; si < nd3; si++ )
					{
						const unsigned int s = diff_subs3[si];
						soa[s*nv+n] += c1[s]*soa[s*nv+nm]; soa[s*nv+n] /= dz[k*ns+s];
					}
				}
				for( int k=(int)nz-2; k>=0; k-- )
				{
					const int n=n0+k*kjump, np=n+kjump;
					for( unsigned int si = 0; si < nd3; si++ )
					{
						const unsigned int s = diff_subs3[si];
						soa[s*nv+n] -= czf[k*ns+s]*soa[s*nv+np];
					}
				}
			}
		}

	}

	M.apply_dirichlet_conditions();
	
	// reset gradient vectors 
//	M.reset_all_gradient_vectors(); 

	return; 
}

// =====================================================================================
//  GPU-resident 3D LOD solver (dual-backend; see BioFVM_diffusion_cuda.{h,cu})
//
//  Drop-in replacement for diffusion_decay_solver__constant_coefficients_LOD_3D with
//  identical numerics. The SoA density field stays resident on the device across
//  steps; we only upload when the host SoA was modified out-of-band (aos_dirty path,
//  surfaced here as M.soa_dirty-style bookkeeping in simulate_diffusion_decay), and
//  download the result into M.soa_p so the existing SoA-authoritative protocol in
//  simulate_diffusion_decay continues to work unchanged.
//
//  NOTE (current PoC scope): secretion/uptake still runs on the CPU against soa_p, so
//  we upload host->device before each solve and download after. The next step (the
//  secretion/uptake kernel) removes that per-step round-trip by keeping the field on
//  the device and applying a compact source/sink list there.
// =====================================================================================
void diffusion_decay_solver__constant_coefficients_LOD_3D_GPU( Microenvironment& M, double dt )
{
	if( M.mesh.regular_mesh == false || M.mesh.Cartesian_mesh == false )
	{
		std::cout << "Error: GPU LOD solver requires a regular Cartesian mesh." << std::endl << std::endl;
		return;
	}

	// Build the Thomas coefficients on first use by delegating the (one-time) setup
	// to the CPU solver. That call also performs a full first solve step (setup and
	// solve are fused in the CPU routine), which is numerically identical to what the
	// GPU path would do — so we let it advance this first step and return, rather than
	// solving a second time on top of it (which would double-apply the first step).
	if( !M.diffusion_solver_setup_done )
	{
		diffusion_decay_solver__constant_coefficients_LOD_3D( M, dt );
		return;
	}

	// Ensure the resident device field exists (built once from the Thomas coeffs),
	// stored on M.gpu_field_handle so the secretion kernel can share it.
	gpu_field* g = gpu_ensure_field( M );

	// Dirichlet conditions are imposed on the host SoA before upload (matches the CPU
	// solver, which calls apply_dirichlet_conditions before each sweep). For the PoC we
	// enforce them on host; the device kernel hook will take over with field-residency.
	M.apply_dirichlet_conditions();

	// Standalone solver: upload current host SoA, solve, download result back. (The
	// resident combined path in simulate_diffusion_and_secretion_gpu skips the per-step
	// transfer.)
	double* soa = M.get_soa_p();
	gpu_upload( g, soa );
	gpu_solve_3D_LOD( g );
	gpu_download( g, soa );

	M.apply_dirichlet_conditions();
	return;
}

// Build (once) and return the resident device field for M, caching it on
// M.gpu_field_handle. Rebuilds if geometry/substrate count changed. Requires the
// Thomas coefficients to be set up (diffusion_solver_setup_done == true).
gpu_field* gpu_ensure_field( Microenvironment& M )
{
	const unsigned int nx = M.mesh.x_coordinates.size();
	const unsigned int ny = M.mesh.y_coordinates.size();
	const unsigned int nz = M.mesh.z_coordinates.size();
	const unsigned int ns = M.number_of_densities();
	const unsigned int nv = nx*ny*nz;

	gpu_field* g = (gpu_field*)M.gpu_field_handle;
	// Rebuild key: encode geometry so a resize invalidates the cached field.
	static unsigned int cached_nv = 0, cached_ns = 0;
	if( g != nullptr && nv == cached_nv && ns == cached_ns )
		return g;

	if( g ) { gpu_field_free( g ); g = nullptr; }

	gpu_solver_params P;
	P.nx=nx; P.ny=ny; P.nz=nz; P.ns=ns; P.nv=nv;
	P.c1.resize(ns);
	P.denom_x.resize(nx*ns); P.cx.resize(nx*ns);
	P.denom_y.resize(ny*ns); P.cy.resize(ny*ns);
	P.denom_z.resize(nz*ns); P.cz.resize(nz*ns);
	for( unsigned int s=0; s<ns; ++s )
	{
		P.c1[s] = M.thomas_constant1[s];
		if( M.diffusion_coefficients[s] == 0.0 )
		{
			const double f = 1.0 + M.thomas_constant2[s];   // 3D LOD: 1/(1+c2)^3
			P.nodiff_subs.push_back(s);
			P.nodiff_decay.push_back( 1.0/(f*f*f) );
		}
		else
			P.diff_subs.push_back(s);
		for( unsigned int i=0;i<nx;++i){ P.denom_x[i*ns+s]=M.thomas_denomx[i][s]; P.cx[i*ns+s]=M.thomas_cx[i][s]; }
		for( unsigned int j=0;j<ny;++j){ P.denom_y[j*ns+s]=M.thomas_denomy[j][s]; P.cy[j*ns+s]=M.thomas_cy[j][s]; }
		for( unsigned int k=0;k<nz;++k){ P.denom_z[k*ns+s]=M.thomas_denomz[k][s]; P.cz[k*ns+s]=M.thomas_cz[k][s]; }
	}
	g = gpu_field_alloc( P );
	M.gpu_field_handle = (void*)g;
	cached_nv = nv; cached_ns = ns;
	return g;
}

#ifdef __AVX2__
// LOD x-sweep for one block of XR=32 rows of one substrate plane, with the transposes
// fused into the Thomas passes (2026-11 rework of the gather -> solve -> scatter loop).
// Forward: two columns per step are built from 128-bit row loads + insert/unpack (the
// transpose happens in registers) and the chain value stays in a register; the results
// go to buf, which the back substitution needs. Backward: chain in a register, results
// are transposed back and written straight into the rows. Per element the arithmetic is
// the same expression in the same order as the scalar loop ((a + c1*b)/d, then
// a - c*b), so the field is bit-identical to it. Rows past nr read zeros and write to
// a sink. Standalone 63x63, 4 diffusing substrates, one P-core: 15.9 -> 9.0 us per
// x-sweep (128x128: 73 -> 40 us); the store->reload of the chain through buf was the
// latency bottleneck, not the divider (an exact FMA-refined division was no faster).
static void lod2d_x_block_fused( double* plane, unsigned int nr, unsigned int nx, unsigned int ns,
	unsigned int s, double c1, const double* dxs, const double* cxs, double* __restrict__ buf,
	const double* zrow, double* sink )
{
	const unsigned int XR = 32, NG = XR/4;
	const double* rp[XR]; double* wp[XR];
	for( unsigned int r=0; r<XR; r++ )
	{ rp[r] = r<nr ? plane + (size_t)r*nx : zrow; wp[r] = r<nr ? plane + (size_t)r*nx : sink; }
	const __m256d vc1 = _mm256_set1_pd( c1 );
	__m256d prv[NG];
	// columns 0 and 1 (nx >= 2 here)
	{
		const __m256d d0 = _mm256_set1_pd( dxs[s] ), d1 = _mm256_set1_pd( dxs[ns+s] );
		_Pragma("GCC unroll 8")
		for( unsigned int g=0; g<NG; g++ )
		{
			const double* const* R = rp + 4*g;
			__m256d A = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_loadu_pd( R[0] ) ), _mm_loadu_pd( R[2] ), 1 );
			__m256d B = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_loadu_pd( R[1] ) ), _mm_loadu_pd( R[3] ), 1 );
			__m256d q0 = _mm256_div_pd( _mm256_unpacklo_pd( A, B ), d0 );
			__m256d q1 = _mm256_div_pd( _mm256_add_pd( _mm256_unpackhi_pd( A, B ), _mm256_mul_pd( vc1, q0 ) ), d1 );
			_mm256_storeu_pd( buf + 4*g, q0 ); _mm256_storeu_pd( buf + XR + 4*g, q1 ); prv[g] = q1;
		}
	}
	unsigned int i = 2;
	for( ; i+1 < nx; i += 2 )
	{
		const __m256d da = _mm256_set1_pd( dxs[i*ns+s] ), db = _mm256_set1_pd( dxs[(i+1)*ns+s] );
		_Pragma("GCC unroll 8")
		for( unsigned int g=0; g<NG; g++ )
		{
			const double* const* R = rp + 4*g;
			__m256d A = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_loadu_pd( R[0]+i ) ), _mm_loadu_pd( R[2]+i ), 1 );
			__m256d B = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_loadu_pd( R[1]+i ) ), _mm_loadu_pd( R[3]+i ), 1 );
			__m256d qa = _mm256_div_pd( _mm256_add_pd( _mm256_unpacklo_pd( A, B ), _mm256_mul_pd( vc1, prv[g] ) ), da );
			__m256d qb = _mm256_div_pd( _mm256_add_pd( _mm256_unpackhi_pd( A, B ), _mm256_mul_pd( vc1, qa ) ), db );
			_mm256_storeu_pd( buf + i*XR + 4*g, qa ); _mm256_storeu_pd( buf + (i+1)*XR + 4*g, qb ); prv[g] = qb;
		}
	}
	if( i < nx )
	{
		const __m256d da = _mm256_set1_pd( dxs[i*ns+s] );
		for( unsigned int g=0; g<NG; g++ )
		{
			const double* const* R = rp + 4*g;
			__m256d c = _mm256_set_pd( R[3][i], R[2][i], R[1][i], R[0][i] );
			_mm256_storeu_pd( buf + i*XR + 4*g, _mm256_div_pd( _mm256_add_pd( c, _mm256_mul_pd( vc1, prv[g] ) ), da ) );
		}
	}
	// back substitution + scatter, two columns (hi-1, hi) per step
	__m256d nxt[NG];
	for( unsigned int g=0; g<NG; g++ ) { nxt[g] = _mm256_loadu_pd( buf + (nx-1)*XR + 4*g ); }
	int hi = (int)nx - 1;
	while( hi >= 1 )
	{
		const __m256d ca = _mm256_set1_pd( cxs[(hi-1)*ns+s] );
		const __m256d cb = hi >= 2 ? _mm256_set1_pd( cxs[(hi-2)*ns+s] ) : _mm256_setzero_pd();
		_Pragma("GCC unroll 8")
		for( unsigned int g=0; g<NG; g++ )
		{
			double* const* W = wp + 4*g;
			__m256d vh = nxt[g];
			__m256d vl = _mm256_sub_pd( _mm256_loadu_pd( buf + (hi-1)*XR + 4*g ), _mm256_mul_pd( ca, vh ) );
			__m256d lo = _mm256_unpacklo_pd( vl, vh ), hh = _mm256_unpackhi_pd( vl, vh );
			_mm_storeu_pd( W[0]+hi-1, _mm256_castpd256_pd128( lo ) ); _mm_storeu_pd( W[2]+hi-1, _mm256_extractf128_pd( lo, 1 ) );
			_mm_storeu_pd( W[1]+hi-1, _mm256_castpd256_pd128( hh ) ); _mm_storeu_pd( W[3]+hi-1, _mm256_extractf128_pd( hh, 1 ) );
			nxt[g] = hi >= 2 ? _mm256_sub_pd( _mm256_loadu_pd( buf + (hi-2)*XR + 4*g ), _mm256_mul_pd( cb, vl ) ) : vl;
		}
		hi -= 2;
	}
	if( hi == 0 )
	{
		for( unsigned int g=0; g<NG; g++ )
		{ double v[4]; _mm256_storeu_pd( v, nxt[g] ); for( int l=0; l<4; l++ ) { wp[4*g+l][0] = v[l]; } }
	}
}
#endif

void diffusion_decay_solver__constant_coefficients_LOD_2D( Microenvironment& M, double dt )
{
	if( M.mesh.regular_mesh == false )
	{
		std::cout << "Error: This algorithm is written for regular Cartesian meshes. Try: something else." << std::endl << std::endl; 
		return; 
	}
	
	// constants for the linear solver (Thomas algorithm) 
	
	if( !M.diffusion_solver_setup_done )
	{
		std::cout << std::endl << "Using method " << __FUNCTION__ << " (2D LOD with Thomas Algorithm) ... " << std::endl << std::endl;  
		
		M.thomas_denomx.resize( M.mesh.x_coordinates.size() , M.zero );
		M.thomas_cx.resize( M.mesh.x_coordinates.size() , M.zero );

		M.thomas_denomy.resize( M.mesh.y_coordinates.size() , M.zero );
		M.thomas_cy.resize( M.mesh.y_coordinates.size() , M.zero );
		
		// define constants and pre-computed quantities 

		M.thomas_i_jump = 1; 
		M.thomas_j_jump = M.mesh.x_coordinates.size(); 

		M.thomas_constant1 =  M.diffusion_coefficients; //   dt*D/dx^2 
		M.thomas_constant1a = M.zero; // -dt*D/dx^2; 
		M.thomas_constant2 =  M.decay_rates; // (1/2)*dt*lambda 
		M.thomas_constant3 = M.one; // 1 + 2*constant1 + constant2; 
		M.thomas_constant3a = M.one; // 1 + constant1 + constant2; 
		
		M.thomas_constant1 *= dt; 
		M.thomas_constant1 /= M.mesh.dx; 
		M.thomas_constant1 /= M.mesh.dx; 

		M.thomas_constant1a = M.thomas_constant1; 
		M.thomas_constant1a *= -1.0; 

		M.thomas_constant2 *= dt; 
		M.thomas_constant2 *= 0.5; // for splitting via LOD

		M.thomas_constant3 += M.thomas_constant1; 
		M.thomas_constant3 += M.thomas_constant1; 
		M.thomas_constant3 += M.thomas_constant2; 

		M.thomas_constant3a += M.thomas_constant1; 
		M.thomas_constant3a += M.thomas_constant2; 
		
		// Thomas solver coefficients 

		M.thomas_cx.assign( M.mesh.x_coordinates.size() , M.thomas_constant1a ); 
		M.thomas_denomx.assign( M.mesh.x_coordinates.size()  , M.thomas_constant3 ); 
		M.thomas_denomx[0] = M.thomas_constant3a; 
		M.thomas_denomx[ M.mesh.x_coordinates.size()-1 ] = M.thomas_constant3a; 
		if( M.mesh.x_coordinates.size() == 1 )
		{ M.thomas_denomx[0] = M.one; M.thomas_denomx[0] += M.thomas_constant2; } 

		M.thomas_cx[0] /= M.thomas_denomx[0]; 
		for( unsigned int i=1 ; i <= M.mesh.x_coordinates.size()-1 ; i++ )
		{ 
			axpy( &M.thomas_denomx[i] , M.thomas_constant1 , M.thomas_cx[i-1] ); 
			M.thomas_cx[i] /= M.thomas_denomx[i]; // the value at  size-1 is not actually used  
		}

		M.thomas_cy.assign( M.mesh.y_coordinates.size() , M.thomas_constant1a ); 
		M.thomas_denomy.assign( M.mesh.y_coordinates.size()  , M.thomas_constant3 ); 
		M.thomas_denomy[0] = M.thomas_constant3a; 
		M.thomas_denomy[ M.mesh.y_coordinates.size()-1 ] = M.thomas_constant3a; 
		if( M.mesh.y_coordinates.size() == 1 )
		{ M.thomas_denomy[0] = M.one; M.thomas_denomy[0] += M.thomas_constant2; } 

		M.thomas_cy[0] /= M.thomas_denomy[0]; 
		for( unsigned int i=1 ; i <= M.mesh.y_coordinates.size()-1 ; i++ )
		{ 
			axpy( &M.thomas_denomy[i] , M.thomas_constant1 , M.thomas_cy[i-1] ); 
			M.thomas_cy[i] /= M.thomas_denomy[i]; // the value at  size-1 is not actually used  
		}

		M.diffusion_solver_setup_done = true; 
	}

	// SoA inlined 2D LOD passes
	{
		const unsigned int nx2 = M.mesh.x_coordinates.size();
		const unsigned int ny2 = M.mesh.y_coordinates.size();
		const unsigned int ns2 = M.number_of_densities();
		const unsigned int nv2 = nx2 * ny2;
		const int ijump2 = M.thomas_i_jump;
		const int jjump2 = M.thomas_j_jump;
		double* __restrict__ soa2 = M.soa_p;

		static std::vector<double> dx2, cxf2, dy2, cyf2, c1f2, idx2; // idx2 = 1/dx2 (opt-in path)
		static std::vector<double> decay_factor2;
		static std::vector<unsigned int> diff_subs2;   // indices of D>0 substrates
		static std::vector<unsigned int> nodiff_subs2; // indices of D=0 substrates
		static Microenvironment* last_M_2D = nullptr;
		if( dx2.size() != nx2 * ns2 || &M != last_M_2D )
		{
			dx2.resize(nx2*ns2); cxf2.resize(nx2*ns2); idx2.resize(nx2*ns2);
			dy2.resize(ny2*ns2); cyf2.resize(ny2*ns2);
			c1f2.resize(ns2);
			decay_factor2.resize(ns2, 1.0);
			diff_subs2.clear(); nodiff_subs2.clear();
			for( unsigned int s=0; s<ns2; s++ )
			{
				c1f2[s] = M.thomas_constant1[s];
				if( M.diffusion_coefficients[s] == 0.0 )
				{
					// 2D LOD: two half-steps each apply 1/(1+c2); combined: 1/(1+c2)^2
					const double f = 1.0 + M.thomas_constant2[s];
					decay_factor2[s] = 1.0 / (f * f);
					nodiff_subs2.push_back(s);
				}
				else { diff_subs2.push_back(s); }
				for( unsigned int i=0; i<nx2; i++ )
				{ dx2[i*ns2+s]=M.thomas_denomx[i][s]; cxf2[i*ns2+s]=M.thomas_cx[i][s]; idx2[i*ns2+s]=1.0/M.thomas_denomx[i][s]; }
				for( unsigned int j=0; j<ny2; j++ )
				{ dy2[j*ns2+s]=M.thomas_denomy[j][s]; cyf2[j*ns2+s]=M.thomas_cy[j][s]; }
			}
			last_M_2D = &M;
		}
		const unsigned int nd2 = diff_subs2.size();
		const unsigned int nn2 = nodiff_subs2.size();

		// scalar decay for zero-diffusion substrates: substrate-outer so the inner loop
		// is a contiguous, vectorizable scale of one substrate plane.
		if( nn2 > 0 )
		{
			#pragma omp parallel for
			for( unsigned int v0=0; v0<nv2; v0+=1024 )
			{
				const unsigned int v1 = ( v0 + 1024 < nv2 ) ? v0 + 1024 : nv2;
				for( unsigned int si=0; si<nn2; si++ )
				{
					const unsigned int s = nodiff_subs2[si];
					const double f = decay_factor2[s];
					double* __restrict__ p = soa2 + (size_t)s*nv2;
					#pragma omp simd
					for( unsigned int v=v0; v<v1; v++ ) p[v] *= f;
				}
			}
		}

		// x-diffusion, row-blocked. Each x-line is a serial Thomas recurrence; the old loop
		// only had the ~5 substrates (stride nv) as independent work per step of the chain,
		// so it was latency-bound on one division per element.
		// Here XR adjacent rows of one substrate are copied into a small transposed buffer
		// buf[i*XR + r] and solved together: every step of the chain is one SIMD op over
		// XR rows (XR=32 -> 8 independent AVX2 chains, enough to hide div/FMA latency).
		// Same arithmetic, same order per element ((a + c1*b) / d, then a - c*b): the
		// result is bit-identical to the previous loop. Standalone 63x63, 4 diffusing
		// substrates, one P-core: 33.4 us -> 15.3 us per x-sweep.
		M.apply_dirichlet_conditions();
		{
			// BIOFVM_LOD_RECIPROCAL=1: see the forward sweep below. Read once per process.
			static const bool lod_reciprocal = []{
				const char* e = std::getenv( "BIOFVM_LOD_RECIPROCAL" );
				return e != nullptr && e[0] == '1';
			}();
			const unsigned int XR = 32;
			const unsigned int n_rblocks = (ny2 + XR - 1) / XR;
			const unsigned int n_tasks = n_rblocks * nd2;
			#pragma omp parallel
			{
				static thread_local std::vector<double> buf_storage;
				if( buf_storage.size() < (size_t)nx2 * XR ) buf_storage.resize( (size_t)nx2 * XR );
				double* __restrict__ buf = buf_storage.data();
#ifdef __AVX2__
				static thread_local std::vector<double> zrow_storage, sink_storage;
				if( zrow_storage.size() < nx2 ) { zrow_storage.assign( nx2, 0.0 ); sink_storage.resize( nx2 ); }
				const bool fused = !lod_reciprocal && ijump2 == 1 && nx2 >= 2;
#endif
				#pragma omp for schedule(static)
				for( unsigned int t=0; t < n_tasks; t++ )
				{
					const unsigned int jb = t / nd2;
					const unsigned int s = diff_subs2[ t % nd2 ];
					const unsigned int j_lo = jb * XR;
					const unsigned int nr = ( j_lo + XR < ny2 ) ? XR : ny2 - j_lo;
					double* __restrict__ plane = soa2 + (size_t)s*nv2 + (size_t)j_lo*jjump2;
#ifdef __AVX2__
					if( fused )
					{
						lod2d_x_block_fused( plane, nr, nx2, ns2, s, c1f2[s], dx2.data(), cxf2.data(), buf,
							zrow_storage.data(), sink_storage.data() );
						continue;
					}
#endif
					// gather rows -> buf (unused lanes = 0 so the SIMD loops run full width)
					for( unsigned int r=0; r<nr; r++ )
					{
						const double* __restrict__ row = plane + (size_t)r*jjump2;
						for( unsigned int i=0; i<nx2; i++ ) buf[i*XR + r] = row[i*ijump2];
					}
					for( unsigned int r=nr; r<XR; r++ )
						for( unsigned int i=0; i<nx2; i++ ) buf[i*XR + r] = 0.0;

					const double c1 = c1f2[s];
					if( lod_reciprocal )
					{
						// opt-in: multiply by a cached 1/d (as the y-sweep already does).
						// ~25% faster diffusion; differs from the division at round-off
						// (~3e-15 relative per sweep), so results are no longer bit-identical.
						{
							const double id0 = idx2[s];
							#pragma omp simd
							for( unsigned int r=0; r<XR; r++ ) buf[r] *= id0;
						}
						for( unsigned int i=1; i<nx2; i++ )
						{
							const double id = idx2[i*ns2+s];
							double* __restrict__ cur = buf + i*XR;
							const double* __restrict__ prv = buf + (i-1)*XR;
							#pragma omp simd
							for( unsigned int r=0; r<XR; r++ ) cur[r] = ( cur[r] + c1*prv[r] ) * id;
						}
					}
					else
					{
						{
							const double d0 = dx2[s];
							#pragma omp simd
							for( unsigned int r=0; r<XR; r++ ) buf[r] /= d0;
						}
						for( unsigned int i=1; i<nx2; i++ )
						{
							const double d = dx2[i*ns2+s];
							double* __restrict__ cur = buf + i*XR;
							const double* __restrict__ prv = buf + (i-1)*XR;
							#pragma omp simd
							for( unsigned int r=0; r<XR; r++ ) { cur[r] += c1*prv[r]; cur[r] /= d; }
						}
					}
					for( int i=(int)nx2-2; i>=0; i-- )
					{
						const double c = cxf2[i*ns2+s];
						double* __restrict__ cur = buf + i*XR;
						const double* __restrict__ nxt = buf + (i+1)*XR;
						#pragma omp simd
						for( unsigned int r=0; r<XR; r++ ) cur[r] -= c*nxt[r];
					}
					// scatter buf -> rows
					for( unsigned int r=0; r<nr; r++ )
					{
						double* __restrict__ row = plane + (size_t)r*jjump2;
						for( unsigned int i=0; i<nx2; i++ ) row[i*ijump2] = buf[i*XR + r];
					}
				}
			}
		}

		// y-diffusion: column-blocked. Each (j,s) step processes BW contiguous x-voxels of
		// one row (x is stride-1 in the SoA plane, jjump=nx). BW=64 gives 16 independent
		// AVX2 chains; BW=8 gave only 2 and was latency-bound (8.7 us -> 4.6 us standalone).
		// Tasks are (block, substrate) pairs so OpenMP still has work to split.
		M.apply_dirichlet_conditions();
		const unsigned int BW = 64;
		const unsigned int n_blocks = (nx2 + BW - 1) / BW;
		const unsigned int n_ytasks = n_blocks * nd2;
		#pragma omp parallel for schedule(static)
		for( unsigned int t=0; t < n_ytasks; t++ )
		{
			const unsigned int ib = t / nd2;
			const unsigned int s = diff_subs2[ t % nd2 ];
			const unsigned int i_lo = ib * BW;
			const unsigned int i_hi = ( i_lo + BW < nx2 ) ? i_lo + BW : nx2;
			const unsigned int bw = i_hi - i_lo;
			const double c1 = c1f2[s];
			double* __restrict__ col = soa2 + (size_t)s*nv2 + i_lo; // base of block, row 0
			// forward sweep
			{
				const double inv0 = 1.0 / dy2[s];
				#pragma omp simd
				for( unsigned int b=0; b<bw; b++ )
					col[b] *= inv0;
			}
			for( unsigned int j=1; j<ny2; j++ )
			{
				const double invd = 1.0 / dy2[j*ns2+s];
				double* __restrict__ cur = col + (size_t)j*jjump2;
				const double* __restrict__ prv = col + (size_t)(j-1)*jjump2;
				#pragma omp simd
				for( unsigned int b=0; b<bw; b++ )
					cur[b] = ( cur[b] + c1*prv[b] ) * invd;
			}
			// back substitution
			for( int j=(int)ny2-2; j>=0; j-- )
			{
				const double cy = cyf2[j*ns2+s];
				double* __restrict__ cur = col + (size_t)j*jjump2;
				const double* __restrict__ nxt = col + (size_t)(j+1)*jjump2;
				#pragma omp simd
				for( unsigned int b=0; b<bw; b++ )
					cur[b] -= cy*nxt[b];
			}
		}

		M.apply_dirichlet_conditions();
	}

	// reset gradient vectors
//	M.reset_all_gradient_vectors();

	return;
}

void diffusion_decay_explicit_uniform_rates( Microenvironment& M, double dt )
{
	using std::vector; 
	using std::cout; 
	using std::endl; 

	// static int n_jump_i = 1; 
	// static int n_jump_j = M.mesh.x_coordinates.size(); 
	// static int n_jump_k = M.mesh.x_coordinates.size() * M.mesh.y_coordinates.size(); 

	if( !M.diffusion_solver_setup_done )
	{	
		M.thomas_i_jump = 1; 
		M.thomas_j_jump = M.mesh.x_coordinates.size(); 
		M.thomas_k_jump = M.thomas_j_jump * M.mesh.y_coordinates.size(); 
	
		M.diffusion_solver_setup_done = true; 
	}
	
	if( M.mesh.uniform_mesh == false )
	{
		cout << "Error: This algorithm is written for uniform Cartesian meshes. Try: something else" << endl << endl; 
		return; 
	}

	// double buffering to reduce memory copy / allocation overhead 

	static vector< vector<double> >* pNew = &(M.temporary_density_vectors1);
	static vector< vector<double> >* pOld = &(M.temporary_density_vectors2);

	// swap the buffers 

	vector< vector<double> >* pTemp = pNew; 
	pNew = pOld; 
	pOld = pTemp; 
	M.p_density_vectors = pNew; 

	// static bool reaction_diffusion_shortcuts_are_set = false; 

	static vector<double> constant1 = (1.0 / ( M.mesh.dx * M.mesh.dx )) * M.diffusion_coefficients;
	static vector<double> constant2 = dt * constant1;
	static vector<double> constant3 = M.one + dt * M.decay_rates;
	static vector<double> constant4 = M.one - dt * M.decay_rates;

	// pre-build per-neighbor-count scaled vectors to avoid per-voxel allocation
	// max connectivity on a regular 3D mesh is 26; cache up to 27 entries
	static vector< vector<double> > neg_constant2_by_n;
	static bool neg_table_built = false;
	if( !neg_table_built )
	{
		neg_constant2_by_n.resize( 27 );
		for( int nn = 0; nn < 27; nn++ )
		{
			neg_constant2_by_n[nn] = constant2;
			for( unsigned int s = 0; s < constant2.size(); s++ )
				neg_constant2_by_n[nn][s] *= -1.0 * nn;
		}
		neg_table_built = true;
	}

	#pragma omp parallel for
	for( unsigned int i=0; i < (*(M.p_density_vectors)).size() ; i++ )
	{
		unsigned int number_of_neighbors = M.mesh.connected_voxel_indices[i].size();

		(*pNew)[i] = (*pOld)[i];
		(*pNew)[i] *= constant4;

		for( unsigned int j=0; j < number_of_neighbors ; j++ )
		{
			axpy( &(*pNew)[i], constant2, (*pOld)[  M.mesh.connected_voxel_indices[i][j] ] );
		}
		// subtract neighbor count * constant2 * pOld[i] without allocating a temp vector
		axpy( &(*pNew)[i], neg_constant2_by_n[number_of_neighbors], (*pOld)[i] );
	}
	
	// reset gradient vectors 
//	M.reset_all_gradient_vectors(); 

	return; 
}

void diffusion_decay_solver__constant_coefficients_LOD_1D( Microenvironment& M, double dt )
{
	if( M.mesh.regular_mesh == false )
	{
		std::cout << "Error: This algorithm is written for regular Cartesian meshes. Try: something else." << std::endl << std::endl; 
		return; 
	}
	
	// constants for the linear solver (Thomas algorithm) 
	
	if( !M.diffusion_solver_setup_done )
	{
		std::cout << std::endl << "Using method " << __FUNCTION__ << " (2D LOD with Thomas Algorithm) ... " << std::endl << std::endl;  
		
		M.thomas_denomx.resize( M.mesh.x_coordinates.size() , M.zero );
		M.thomas_cx.resize( M.mesh.x_coordinates.size() , M.zero );

		// define constants and pre-computed quantities 

		M.thomas_i_jump = 1; 
		M.thomas_j_jump = M.mesh.x_coordinates.size(); 

		M.thomas_constant1 =  M.diffusion_coefficients; //   dt*D/dx^2 
		M.thomas_constant1a = M.zero; // -dt*D/dx^2; 
		M.thomas_constant2 =  M.decay_rates; // (1/2)*dt*lambda 
		M.thomas_constant3 = M.one; // 1 + 2*constant1 + constant2; 
		M.thomas_constant3a = M.one; // 1 + constant1 + constant2; 
		
		M.thomas_constant1 *= dt; 
		M.thomas_constant1 /= M.mesh.dx; 
		M.thomas_constant1 /= M.mesh.dx; 

		M.thomas_constant1a = M.thomas_constant1; 
		M.thomas_constant1a *= -1.0; 

		M.thomas_constant2 *= dt; 
		M.thomas_constant2 *= 1; // no splitting via LOD

		M.thomas_constant3 += M.thomas_constant1; 
		M.thomas_constant3 += M.thomas_constant1; 
		M.thomas_constant3 += M.thomas_constant2; 

		M.thomas_constant3a += M.thomas_constant1; 
		M.thomas_constant3a += M.thomas_constant2; 
		
		// Thomas solver coefficients 

		M.thomas_cx.assign( M.mesh.x_coordinates.size() , M.thomas_constant1a ); 
		M.thomas_denomx.assign( M.mesh.x_coordinates.size()  , M.thomas_constant3 ); 
		M.thomas_denomx[0] = M.thomas_constant3a; 
		M.thomas_denomx[ M.mesh.x_coordinates.size()-1 ] = M.thomas_constant3a; 
		if( M.mesh.x_coordinates.size() == 1 )
		{ M.thomas_denomx[0] = M.one; M.thomas_denomx[0] += M.thomas_constant2; } 

		M.thomas_cx[0] /= M.thomas_denomx[0]; 
		for( unsigned int i=1 ; i <= M.mesh.x_coordinates.size()-1 ; i++ )
		{ 
			axpy( &M.thomas_denomx[i] , M.thomas_constant1 , M.thomas_cx[i-1] ); 
			M.thomas_cx[i] /= M.thomas_denomx[i]; // the value at  size-1 is not actually used  
		}

		M.diffusion_solver_setup_done = true; 
	}

	// set the pointer
	
	M.apply_dirichlet_conditions();

	// x-diffusion 
	#pragma omp parallel for 
	for( unsigned int j=0; j < M.mesh.y_coordinates.size() ; j++ )
	{
		// Thomas solver, x-direction

		// remaining part of forward elimination, using pre-computed quantities 
		unsigned int n = M.voxel_index(0,j,0);
		(*M.p_density_vectors)[n] /= M.thomas_denomx[0]; 

		n += M.thomas_i_jump; 
		for( unsigned int i=1; i < M.mesh.x_coordinates.size() ; i++ )
		{
			axpy( &(*M.p_density_vectors)[n] , M.thomas_constant1 , (*M.p_density_vectors)[n-M.thomas_i_jump] ); 
			(*M.p_density_vectors)[n] /= M.thomas_denomx[i]; 
			n += M.thomas_i_jump; 
		}

		// back substitution 
		n = M.voxel_index( M.mesh.x_coordinates.size()-2 ,j,0); 

		for( int i = M.mesh.x_coordinates.size()-2 ; i >= 0 ; i-- )
		{
			naxpy( &(*M.p_density_vectors)[n] , M.thomas_cx[i] , (*M.p_density_vectors)[n+M.thomas_i_jump] ); 
			n -= M.thomas_i_jump; 
		}
	}

	M.apply_dirichlet_conditions();
	
	// reset gradient vectors 
//	M.reset_all_gradient_vectors(); 
	
	return; 
}


};
