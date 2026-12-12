/*
 * test_cell_step.cpp
 *
 * One run of the BioFVM engine path (simulate_diffusion_decay + simulate_cell_sources_and_sinks)
 * on the physigym grid (63x63, dx 1, the 5 substrates' D and decay from config/PhysiCell_settings.xml)
 * with static agents at the config's effective rates, for T minutes. The cell step is chosen by
 * BIOFVM_CELL_STEP (implicit, exp, implicit_strang, exp_strang), the solver by BIOFVM_SOLVER (cn_adi, else LOD_2D);
 * compare runs with
 * exploration/cell_step/cell_step_harness.py.
 *
 * Agents (rates per cell type, V_cell/V_voxel = volume since the voxel is 1 um^3):
 *   64 tumor       V 3  secretes tumor_molecule 1/min (target 1)
 *    8 t_cell      V 2  takes up anti and pro 1/min, secretes cytokine 1/min
 *   32 macrophage  V 2  secretes pro MACRO_PRO and anti MACRO_ANTI 1/min (rules: 0..10)
 *
 * Optional wall influx (exploration/lod2d_bench/configs/influx.xml): drug_1 gets D = 30 and starts at 0;
 * a Dirichlet value INFLUX is set on the x_min wall voxels for drug_1 at t = 0 and removed at T_OFF
 * (after which the wall is zero-flux again), as custom.cpp's set_wall_influx does.
 *
 * usage: test_cell_step DT T OUT.bin [MACRO_PRO MACRO_ANTI [INFLUX T_OFF]]
 * OUT.bin: NV*NS doubles (voxel-major), then the solve wall time in seconds.
 */
#include "../BioFVM.h"
#include "../BioFVM_solvers.h"
#include "../BioFVM_diffusion_cn_adi.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace BioFVM;

int main( int argc, char** argv )
{
	if( argc < 4 ) { std::fprintf( stderr, "usage: %s DT T OUT.bin [MACRO_PRO MACRO_ANTI]\n", argv[0] ); return 2; }
	const double dt = std::atof( argv[1] ), T = std::atof( argv[2] );
	const double macro_pro = argc > 4 ? std::atof( argv[4] ) : 10.0, macro_anti = argc > 5 ? std::atof( argv[5] ) : 10.0;
	const double influx = argc > 6 ? std::atof( argv[6] ) : 0.0, t_off = argc > 7 ? std::atof( argv[7] ) : 1e300;
	const int NX = 63, NY = 63, NS = 5;
	const double D[NS]   = { 3.0, 3.0, influx > 0.0 ? 30.0 : 0.0, 2.0, 0.003 };    // anti, pro, drug_1, tumor_molecule, cytokine
	const double Lam[NS] = { 0.001, 0.001, 0.05, 0.1, 0.01 };

	Microenvironment M;
	M.name = "cell_step";
	M.set_density( 0, "s0", "dimensionless" );
	M.diffusion_coefficients[0] = D[0]; M.decay_rates[0] = Lam[0];
	for( int s = 1; s < NS; s++ )
	{
		M.add_density( "s" + std::to_string( s ), "dimensionless" );
		M.diffusion_coefficients[s] = D[s]; M.decay_rates[s] = Lam[s];
	}
	M.resize_space_uniform( 0.0, NX, 0.0, NY, -0.5, 0.5, 1.0 );
	set_default_microenvironment( &M );
	M.spatial_units = "micron"; M.time_units = "min";
	M.diffusion_decay_solver = cn_adi_solver_requested() ? diffusion_decay_solver__constant_coefficients_CN_ADI_2D
	                                                     : diffusion_decay_solver__constant_coefficients_LOD_2D;

	// smooth non-zero start (drug_1 has D = 0: a disc dose, as physigym gives it)
	for( int v = 0; v < (int)M.mesh.voxels.size(); v++ )
	{
		const double x = v % NX + 0.5, y = v / NX + 0.5;
		for( int s = 0; s < NS; s++ )
			M(v)[s] = 0.2 + 0.5 * std::exp( -( (x-20-6*s)*(x-20-6*s) + (y-30)*(y-30) ) / 50.0 );
		M(v)[2] = influx > 0.0 ? 0.0 : ( ( (x-40)*(x-40) + (y-25)*(y-25) < 100.0 ) ? 1.0 : 0.0 );
	}
	auto set_wall = [&]( bool on ) {
		for( int j = 0; j < NY; j++ )
		{
			const int n = M.voxel_index( 0, j, 0 );
			for( int s = 0; s < NS; s++ ) { M.set_substrate_dirichlet_activation( s, n, false ); }
			if( on ) { M.update_dirichlet_node( n, 2, influx ); }
			else { M.remove_dirichlet_node( n ); }
		}
	};
	if( influx > 0.0 ) { set_wall( true ); }

	struct Kind { int n; double volume; double sec[NS]; double upt[NS]; };
	const Kind kinds[3] = {
		{ 64, 3.0, { 0, 0, 0, 1.0, 0 },                  { 0, 0, 0, 0, 0 } },
		{  8, 2.0, { 0, 0, 0, 0, 1.0 },                  { 1.0, 1.0, 0, 0, 0 } },
		{ 32, 2.0, { macro_anti, macro_pro, 0, 0, 0 },   { 0, 0, 0, 0, 0 } },
	};
	std::mt19937 rng( 1234 );
	std::uniform_real_distribution<double> pos( 1.0, 62.0 );
	std::vector<Basic_Agent*> agents;
	for( const Kind& k : kinds )
		for( int a = 0; a < k.n; a++ )
		{
			Basic_Agent* ag = create_basic_agent();
			ag->register_microenvironment( &M );
			const double x = pos( rng ), y = pos( rng );
			ag->assign_position( x, y, 0.0 );
			for( int s = 0; s < NS; s++ )
			{
				(*ag->secretion_rates)[s] = k.sec[s];
				(*ag->saturation_densities)[s] = 1.0;
				(*ag->uptake_rates)[s] = k.upt[s];
			}
			ag->set_total_volume( k.volume );
			ag->set_internal_uptake_constants( dt );
			agents.push_back( ag );
		}

	const long n = std::lround( T / dt );
	const auto t0 = std::chrono::steady_clock::now();
	const long n_off = influx > 0.0 && t_off < T ? std::lround( t_off / dt ) : -1;
	for( long i = 0; i < n; i++ )
	{
		if( i == n_off ) { set_wall( false ); }
		M.simulate_diffusion_decay( dt );
		M.simulate_cell_sources_and_sinks( dt );
	}
	const double seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();

	std::vector<double> out;
	out.reserve( M.mesh.voxels.size() * NS + 1 );
	for( int v = 0; v < (int)M.mesh.voxels.size(); v++ )
		for( int s = 0; s < NS; s++ ) out.push_back( M(v)[s] );
	out.push_back( seconds );
	std::FILE* f = std::fopen( argv[3], "wb" );
	if( !f ) { std::perror( argv[3] ); return 1; }
	std::fwrite( out.data(), sizeof( double ), out.size(), f );
	std::fclose( f );
	for( Basic_Agent* ag : agents ) delete_basic_agent( ag );
	return 0;
}
