/*
 * test_spectral_vs_lod.cpp
 *
 * Compares BioFVM's LOD_2D diffusion-decay solver (dt = 0.01 min, as in the project config)
 * with the exact spectral step, on the project's 63x63 grid and substrate parameters
 * (D/decay taken from config/PhysiCell_settings.xml: anti_tumoral, pro_tumoral, drug_1,
 * tumor_molecule, cytokine).
 *
 *  Part 1: diffusion + decay only.           Spectral at dt = 0.01 / 0.1 / 1 / 6 / 15 min.
 *  Part 2: with secretion + uptake agents.   Sources are Lie-split at the diffusion step,
 *          exactly as BioFVM does, so the error grows with dt_diffusion.
 *
 * Both go through the real engine path (simulate_diffusion_decay + simulate_cell_sources_and_sinks).
 * Build: make test-spectral
 */
#include "../BioFVM.h"
#include "../BioFVM_solvers.h"
#include "../BioFVM_diffusion_spectral.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace BioFVM;

// grid / substrates / agents are command-line parameters: test_spectral_vs_lod [NX NY NS N_AGENTS]
static int NX = 63, NY = 63, NS = 5, N_AGENTS = 300;
// substrate parameters from config/PhysiCell_settings.xml, cycled if NS > 5
static const double Dc5[5]   = { 3.0, 3.0, 0.0, 2.0, 0.003 };
static double dscale() { const char* e = std::getenv( "SPEC_DSCALE" ); return e ? std::atof( e ) : 1.0; } // multiply every D (stiff-diffusion test)
static const double Lam5[5]  = { 0.001, 0.001, 0.05, 0.1, 0.01 };

// LOD_2D keeps static coefficients keyed on (&M, sizes) and bakes in the dt of its first call,
// so a new Microenvironment at a reused address would silently reuse stale coefficients.
// Run one step on a differently-sized dummy grid to force a re-setup before each LOD run.
static void flush_lod_cache()
{
    Microenvironment D;
    D.set_density( 0, "d", "dimensionless" ); D.diffusion_coefficients[0] = 1.0; D.decay_rates[0] = 0.0;
    D.resize_space_uniform( 0.0, 5.0, 0.0, 7.0, -0.5, 0.5, 1.0 );
    set_default_microenvironment( &D );
    D.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_2D;
    D.simulate_diffusion_decay( 0.01 );
}

struct Result { std::vector<double> field; double seconds; };

static Result run( bool spectral, double dt, double T, bool with_agents )
{
    if( !spectral ) flush_lod_cache();
    Microenvironment M;
    M.name = "spec_vs_lod";
    M.set_density( 0, "s0", "dimensionless" );
    M.diffusion_coefficients[0] = Dc5[0]*dscale(); M.decay_rates[0] = Lam5[0];
    for( int s = 1; s < NS; s++ )
    {
        M.add_density( "s" + std::to_string(s), "dimensionless" );
        M.diffusion_coefficients[s] = Dc5[s%5]*dscale(); M.decay_rates[s] = Lam5[s%5];
    }
    M.resize_space_uniform( 0.0, NX, 0.0, NY, -0.5, 0.5, 1.0 );
    set_default_microenvironment( &M );
    M.spatial_units = "micron"; M.time_units = "min";
    M.diffusion_decay_solver = spectral ? diffusion_decay_solver__constant_coefficients_spectral_2D
                                        : diffusion_decay_solver__constant_coefficients_LOD_2D;

    for( int v = 0; v < (int)M.mesh.voxels.size(); v++ )
    {
        const double x = v % NX, y = v / NX;
        for( int s = 0; s < NS; s++ )
            M(v)[s] = 1.0 + 5.0*std::exp( -((x-NX*0.25-4*s)*(x-NX*0.25-4*s)+(y-NY*0.25)*(y-NY*0.25))/(2*25.0) );
    }

    std::vector<Basic_Agent*> agents;
    if( with_agents )
    {
        srand( 7 );
        for( int a = 0; a < N_AGENTS; a++ )
        {
            Basic_Agent* ag = create_basic_agent();
            ag->register_microenvironment( &M );
            ag->assign_position( (rand()%NX)+0.5, (rand()%NY)+0.5, 0.0 );
            for( int s = 0; s < NS; s++ )
            {
                (*ag->secretion_rates)[s]      = 0.05*(s+1);
                (*ag->saturation_densities)[s] = 5.0;
                (*ag->uptake_rates)[s]         = 0.02*(s+1);
            }
            ag->set_total_volume( 1.0 );
            ag->set_internal_uptake_constants( dt );
            agents.push_back( ag );
        }
    }

    const int n = (int)std::lround( T / dt );
    auto t0 = std::chrono::high_resolution_clock::now();
    for( int i = 0; i < n; i++ )
    {
        M.simulate_diffusion_decay( dt );
        if( with_agents ) M.simulate_cell_sources_and_sinks( dt );
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    Result r;
    r.seconds = std::chrono::duration<double>( t1 - t0 ).count();
    for( int v = 0; v < (int)M.mesh.voxels.size(); v++ )
        for( int s = 0; s < NS; s++ ) r.field.push_back( M(v)[s] );
    for( auto* ag : agents ) delete_basic_agent( ag );
    return r;
}

static void compare( const Result& ref, const Result& x, double& max_rel, double& mass_rel )
{
    double mx = 0, den = 0, sref = 0, sx = 0;
    for( size_t i = 0; i < ref.field.size(); i++ )
    {
        mx = std::fmax( mx, std::fabs( ref.field[i] - x.field[i] ) );
        den = std::fmax( den, std::fabs( ref.field[i] ) );
        sref += ref.field[i]; sx += x.field[i];
    }
    max_rel = mx / den; mass_rel = std::fabs( sx - sref ) / sref;
}

static void row( const char* label, double dt, const Result& ref, const Result& x, double base_seconds )
{
    double mr, ms; compare( ref, x, mr, ms );
    std::printf( "%-8s dt=%-8g %10.2f %12.2e %12.2e %9.1fx\n", label, dt, x.seconds*1e3, mr, ms, base_seconds/x.seconds );
}

int main( int argc, char** argv )
{
    if( argc >= 3 ) { NX = atoi(argv[1]); NY = atoi(argv[2]); }
    if( argc >= 4 ) NS = atoi(argv[3]);
    if( argc >= 5 ) N_AGENTS = atoi(argv[4]);
    std::printf( "grid %dx%d, %d substrates, %d agents\n", NX, NY, NS, N_AGENTS );
    const double T = 15.0;
    const double dts[] = { 0.01, 0.1, 1.0, 3.0, 5.0, 15.0 };
    int fails = 0;

    for( int part = 0; part < 2; part++ )
    {
        const bool agents = ( part == 1 );
        std::printf( "\n=== Part %d: %s, T = %.0f min ===\n", part+1,
            agents ? "diffusion + secretion/uptake" : "diffusion + decay only", T );
        // accuracy reference: LOD_2D with a 5x finer step than the project's 0.01 min
        Result ref = run( false, 0.002, T, agents );
        Result base = run( false, 0.01, T, agents );
        std::printf( "reference = LOD_2D dt=0.002 (%d steps); speedup is relative to LOD_2D dt=0.01 (project default)\n", (int)std::lround(T/0.002) );
        std::printf( "%-17s %10s %12s %12s %10s\n", "solver", "time[ms]", "max rel err", "mass rel err", "speedup" );
        row( "LOD", 0.01, ref, base, base.seconds );
        for( double ld : { 0.1, 1.0, 5.0 } ) { Result l = run( false, ld, T, agents ); row( "LOD", ld, ref, l, base.seconds ); }
        for( double dt : dts )
        {
            Result s = run( true, dt, T, agents );
            row( "spectral", dt, ref, s, base.seconds );
            double mr, ms; compare( ref, s, mr, ms );
            // pure diffusion: the spectral step is exact, so it must sit within LOD's own error at dt=0.002
            if( !agents && mr > 5e-5 ) { std::printf( "  FAIL: spectral error %.2e > 5e-5 vs fine LOD\n", mr ); fails++; }
        }
    }
    std::printf( "\n%s\n", fails ? "TEST FAILED" : "TEST PASSED" );
    return fails ? 1 : 0;
}
