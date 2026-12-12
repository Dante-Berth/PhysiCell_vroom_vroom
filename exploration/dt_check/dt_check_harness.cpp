/*
 * dt_check_harness.cpp -- step 3 of exploration/dt_check/dt_check.py (strict field test).
 *
 * Loads a project's PhysiCell_settings.xml with PhysiCell's own parser and initialize_microenvironment(),
 * so the grid, the substrates, the decay, the initial conditions and the Dirichlet conditions are those
 * of a real run. Then it places static BioFVM agents read from SPEC.bin and advances the field for T
 * minutes with the same calls as test_cell_step.cpp:
 *     simulate_diffusion_decay( dt ); simulate_cell_sources_and_sinks( dt );
 * The scheme is chosen by the environment, as in a real run: BIOFVM_CELL_STEP (implicit, exp_strang, ...)
 * and BIOFVM_SOLVER (cn_adi, else LOD).
 *
 * usage (run from the project directory, so that ./config/... paths resolve):
 *     dt_check_harness CONFIG.xml SPEC.bin DT T OUT.bin
 * SPEC.bin, doubles: NS, N_CELLS, HAS_FIELD, then per cell
 *     x y z volume  secretion[NS] uptake[NS] saturation[NS] net_export[NS],
 * then, if HAS_FIELD, NV*NS densities (voxel-major) that replace the initial field.
 * OUT.bin, doubles: NV*NS densities (voxel-major) after T, then the wall time of the loop (s).
 */
#include "../../BioFVM/BioFVM.h"
#include "../../modules/PhysiCell_settings.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace BioFVM;
using namespace PhysiCell;

static std::vector<double> read_doubles( const char* path )
{
	std::vector<double> v;
	std::FILE* f = std::fopen( path, "rb" );
	if( !f ) { std::perror( path ); std::exit( 1 ); }
	double x;
	while( std::fread( &x, sizeof( double ), 1, f ) == 1 ) { v.push_back( x ); }
	std::fclose( f );
	return v;
}

int main( int argc, char** argv )
{
	if( argc != 6 ) { std::fprintf( stderr, "usage: %s CONFIG.xml SPEC.bin DT T OUT.bin\n", argv[0] ); return 2; }
	const double dt = std::atof( argv[3] ), T = std::atof( argv[4] );

	if( !load_PhysiCell_config_file( argv[1] ) ) { std::fprintf( stderr, "cannot read %s\n", argv[1] ); return 1; }
	initialize_microenvironment();
	Microenvironment& M = microenvironment;
	const int NS = (int)M.number_of_densities();
	const int NV = (int)M.mesh.voxels.size();

	const std::vector<double> spec = read_doubles( argv[2] );
	if( spec.size() < 3 || (int)spec[0] != NS )
	{ std::fprintf( stderr, "SPEC.bin: %d substrates expected\n", NS ); return 1; }
	const long n_cells = std::lround( spec[1] );
	const bool has_field = spec[2] != 0.0;
	const size_t per_cell = 4 + 4 * (size_t)NS;
	const size_t need = 3 + n_cells * per_cell + ( has_field ? (size_t)NV * NS : 0 );
	if( spec.size() != need ) { std::fprintf( stderr, "SPEC.bin: %zu doubles, %zu expected\n", spec.size(), need ); return 1; }

	if( has_field )
	{
		const double* f = spec.data() + 3 + n_cells * per_cell;
		for( int v = 0; v < NV; v++ )
			for( int s = 0; s < NS; s++ ) { M(v)[s] = f[(size_t)v * NS + s]; }
	}

	std::vector<Basic_Agent*> agents;
	for( long c = 0; c < n_cells; c++ )
	{
		const double* p = spec.data() + 3 + c * per_cell;
		Basic_Agent* ag = create_basic_agent();
		ag->register_microenvironment( &M );
		ag->assign_position( p[0], p[1], p[2] );
		if( ag->get_current_voxel_index() < 0 ) { delete_basic_agent( ag ); continue; }   // outside the domain
		for( int s = 0; s < NS; s++ )
		{
			(*ag->secretion_rates)[s] = p[4 + s];
			(*ag->uptake_rates)[s] = p[4 + NS + s];
			(*ag->saturation_densities)[s] = p[4 + 2 * NS + s];
			(*ag->net_export_rates)[s] = p[4 + 3 * NS + s];
		}
		ag->set_total_volume( p[3] );
		ag->set_internal_uptake_constants( dt );
		agents.push_back( ag );
	}

	const long n = std::lround( T / dt );
	const auto t0 = std::chrono::steady_clock::now();
	for( long i = 0; i < n; i++ )
	{
		M.simulate_diffusion_decay( dt );
		M.simulate_cell_sources_and_sinks( dt );
	}
	const double seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();

	std::vector<double> out;
	out.reserve( (size_t)NV * NS + 1 );
	for( int v = 0; v < NV; v++ )
		for( int s = 0; s < NS; s++ ) { out.push_back( M(v)[s] ); }
	out.push_back( seconds );
	std::FILE* f = std::fopen( argv[5], "wb" );
	if( !f ) { std::perror( argv[5] ); return 1; }
	std::fwrite( out.data(), sizeof( double ), out.size(), f );
	std::fclose( f );
	std::fprintf( stderr, "dt_check_harness: %d voxels, %d substrates, %zu agents, %ld steps, %.3f s\n",
	              NV, NS, agents.size(), n, seconds );
	for( Basic_Agent* ag : agents ) { delete_basic_agent( ag ); }
	return 0;
}
