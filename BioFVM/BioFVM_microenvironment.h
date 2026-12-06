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

#ifndef __BioFVM_microenvironment_h__
#define __BioFVM_microenvironment_h__

#include <atomic>
#include <memory>
#include <sstream>
#include "BioFVM_mesh.h"
#include "BioFVM_agent_container.h"
#include "BioFVM_MultiCellDS.h"

namespace BioFVM{

/* and now some gradients */ 
typedef std::vector<double> gradient; 

/*! /brief   */

class Basic_Agent;
struct gpu_field; // opaque device-field handle (BioFVM_diffusion_cuda)

class Microenvironment
{
 private:
	friend std::ostream& operator<<(std::ostream& os, const Microenvironment& S);  

	/*! For internal use and accelerations in solvers */
	std::vector< std::vector<double> > temporary_density_vectors1;
	/*! For internal use and accelerations in solvers */
	std::vector< std::vector<double> > temporary_density_vectors2;

	// SoA flat buffer: layout [substrate * n_voxels + voxel]
	// Eliminates pointer indirection and moves working set into L1 cache
	// for the Thomas solver passes. Packed from AoS before diffusion,
	// unpacked back to AoS after.
	std::vector<double> soa_density1;
	std::vector<double> soa_density2;
	double* soa_p;   // points to current SoA buffer (authoritative after first diffusion step)
	double* soa_old; // points to previous SoA buffer (used by explicit solver)
	bool soa_is_authoritative; // true: soa_p is up-to-date; p_density_vectors may be stale

	// Lazy-sync dirty flags to eliminate the per-step AoS<->SoA transpose.
	//   aos_dirty: AoS (p_density_vectors) has writes not yet in SoA  -> pack before solve
	//   soa_dirty: SoA has results not yet in AoS                     -> unpack before AoS read
	// Both start false (buffers equal). Secretion writes SoA (sets soa_dirty);
	// external AoS writes set aos_dirty; readers/writers call the sync helpers below.
	bool aos_dirty;
	bool soa_dirty;

	void pack_to_soa( void );         // AoS -> SoA
	void unpack_from_soa( void );     // SoA -> AoS
	void resize_soa_buffers( void );  // called from all resize_space / resize_densities paths
	void sync_soa_from_aos_if_dirty( void ); // pack only if aos_dirty
	void sync_aos_from_soa_if_dirty( void ); // unpack only if soa_dirty

	// GPU residency: when true, the device field (gpu_field_handle) is authoritative
	// and soa_p is stale. Set by simulate_diffusion_and_secretion_gpu (which no longer
	// downloads each step); cleared by sync_soa_from_gpu_if_resident(), which downloads
	// device -> soa_p exactly when a host SoA access is about to occur.
	bool gpu_resident = false;
	void sync_soa_from_gpu_if_resident( void );
	
	/*! for internal use in bulk source/sink solvers */
	std::vector< std::vector<double> > bulk_source_sink_solver_temp1; 
	std::vector< std::vector<double> > bulk_source_sink_solver_temp2; 
	std::vector< std::vector<double> > bulk_source_sink_solver_temp3; 
	bool bulk_source_sink_solver_setup_done; 

	
	/*! stores pointer to current density solutions. Access via operator() functions. */ 
	std::vector< std::vector<double> >* p_density_vectors; 
	
	std::vector< std::vector<gradient> > gradient_vectors; 
	std::vector<bool> gradient_vector_computed; 

	// Lazy gradients: compute_all_gradient_vectors() copies the field into
	// gradient_snapshot and starts a new epoch; a voxel is filled from the snapshot on
	// its first read in that epoch. Stamp 2*epoch = filled, 2*epoch-1 = being filled.
	std::vector<double> gradient_snapshot;
	// Copyable (upstream code copies Microenvironment by value): a copy takes the stamps,
	// so its unfilled voxels fill from its own copy of the snapshot.
	struct Gradient_Stamps
	{
		std::unique_ptr< std::atomic<unsigned int>[] > p;
		unsigned int size = 0;
		Gradient_Stamps() = default;
		Gradient_Stamps( const Gradient_Stamps& o ) { *this = o; }
		Gradient_Stamps& operator=( const Gradient_Stamps& o )
		{
			if( this == &o ) { return *this; }
			resize( o.size );
			for( unsigned int n=0; n < size; n++ ) { p[n].store( o.p[n].load( std::memory_order_relaxed ), std::memory_order_relaxed ); }
			return *this;
		}
		void resize( unsigned int n )
		{
			p.reset( n ? new std::atomic<unsigned int>[n] : nullptr );
			size = n;
			for( unsigned int i=0; i < n; i++ ) { p[i].store( 0, std::memory_order_relaxed ); }
		}
	};
	Gradient_Stamps gradient_stamp;
	unsigned int gradient_epoch = 0;
	bool gradient_lazy_active = false;
	void ensure_gradient_filled( unsigned int n );
	void fill_gradient_from_snapshot( unsigned int n );

	
	/*! helpful for solvers -- resize these whenever adding/removing substrates */ 
	std::vector<double> one; 
	std::vector<double> zero; 
	std::vector<double> one_half; 
	std::vector<double> one_third; 
	
	/*! for internal use in diffusion solvers : these make the solvers safe across microenvironments ""*/ 
	std::vector< std::vector<double> > thomas_temp1; 
	std::vector< std::vector<double> > thomas_temp2; 
	std::vector<double> thomas_constant1x; 
	std::vector<double> thomas_constant1y; 
	std::vector<double> thomas_constant1z; 
	std::vector<double> thomas_neg_constant1x; 
	std::vector<double> thomas_neg_constant1y; 
	std::vector<double> thomas_neg_constant1z; 
	bool thomas_setup_done; 
	int thomas_i_jump; 
	int thomas_j_jump; 
	int thomas_k_jump; 
	std::vector<double> thomas_constant1; 
	std::vector<double> thomas_constant1a; 
	std::vector<double> thomas_constant2;
	std::vector<double> thomas_constant3;
	std::vector<double> thomas_constant3a;
	std::vector< std::vector<double> > thomas_denomx;
	std::vector< std::vector<double> > thomas_cx;
	std::vector< std::vector<double> > thomas_denomy;
	std::vector< std::vector<double> > thomas_cy;
	std::vector< std::vector<double> > thomas_denomz;
	std::vector< std::vector<double> > thomas_cz;
	bool diffusion_solver_setup_done; 
	
	// on "resize density" type operations, need to extend all of these 
	
	/*
	std::vector<int> dirichlet_indices; 
	std::vector< std::vector<double> > dirichlet_value_vectors; 
	std::vector<bool> dirichlet_node_map; 
	*/
	std::vector< std::vector<double> > dirichlet_value_vectors; 
	std::vector<bool> dirichlet_activation_vector; 
	// cache of voxel indices with is_Dirichlet == true, see apply_dirichlet_conditions()
	std::vector<unsigned int> dirichlet_voxel_list;
	bool dirichlet_list_dirty;
	unsigned int dirichlet_list_nv;
	
	/* new in Version 1.7.0 -- activation vectors can be specified 
	   on a voxel-by-voxel basis */ 
	   
	std::vector< std::vector<bool> > dirichlet_activation_vectors; 
	
 public:
	
	/*! The mesh for the diffusing quantities */ 
	Cartesian_Mesh mesh;
	Agent_Container * agent_container;	
	std::string spatial_units; 
	std::string time_units; 
	std::string name; 

	// diffusing entities 
	std::vector< std::string > density_names; 
	std::vector< std::string > density_units; 
 
	// coefficients 
	std::vector< double > diffusion_coefficients; 
	std::vector< double > decay_rates; 
	
	std::vector< std::vector<double> > supply_target_densities_times_supply_rates; 
	std::vector< std::vector<double> > supply_rates; 
	std::vector< std::vector<double> > uptake_rates; 
	void update_rates( void ); 
	
	Microenvironment(); 
	Microenvironment(std::string name);
	
	void (*diffusion_decay_solver)( Microenvironment&, double); 
	void (*bulk_supply_rate_function)( Microenvironment* pMicroenvironment, int voxel_index, std::vector<double>* write_destination );
	void (*bulk_supply_target_densities_function)( Microenvironment* pMicroenvironment, int voxel_index, std::vector<double>* write_destination );
	void (*bulk_uptake_rate_function)( Microenvironment* pMicroenvironment, int voxel_index, std::vector<double>* write_destination );
		
	/*! functions to simplify size queries */ 
	
	unsigned int number_of_densities( void ) { return (*p_density_vectors)[0].size(); }
	unsigned int number_of_voxels( void ) { return mesh.voxels.size(); }
	unsigned int number_of_voxel_faces( void ); 

 	
	void auto_choose_diffusion_decay_solver( void ); 
	
	// Only use this on non-Cartesian meshes. It's a fail-safe. 
	void resize_voxels( int new_number_of_voxes ); 
	
	void resize_space( int x_nodes, int y_nodes, int z_nodes ); 
	void resize_space( double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , int x_nodes, int y_nodes, int z_nodes );  
	void resize_space( double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , double dx_new , double dy_new , double dz_new ); 
	void resize_space_uniform( double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , double dx_new ); 

	void resize_densities( int new_size );
	void sync_to_aos_if_needed( void ); // SoA -> AoS only when p_density_vectors is needed
	double* get_soa_p( void ) { return soa_p; } // raw SoA pointer for hot-path agent access
	// Public hot-path guard: flush pending AoS writes into SoA before a writer touches
	// get_soa_p() (e.g. SoA-direct secretion after a cell sensed the field this step).
	void sync_soa_before_soa_write( void ) { if( aos_dirty ) { sync_soa_from_aos_if_dirty(); } }
	void add_density( void );
	void add_density( std::string name , std::string units );
	void add_density( std::string name , std::string units, double diffusion_constant, double decay_rate ); 

	void set_density( int index , std::string name , std::string units ); 
	void set_density( int index , std::string name , std::string units , double diffusion_constant , double decay_rate ); 

	int find_density_index( std::string name ); 
	
	int voxel_index( int i, int j, int k ); 
	std::vector<unsigned int> cartesian_indices( int n ); 
	
	int nearest_voxel_index( std::vector<double>& position ); 
	std::vector<unsigned int> nearest_cartesian_indices( std::vector<double>& position ); 
	Voxel& nearest_voxel( std::vector<double>& position ); 
	Voxel& voxels( int voxel_index );
	std::vector<double>& nearest_density_vector( std::vector<double>& position );  
	std::vector<double>& nearest_density_vector( int voxel_index );  

	/*! access the density vector at  [ X(i),Y(j),Z(k) ] */
	std::vector<double>& operator()( int i, int j, int k ); 
	/*! access the density vector at  [ X(i),Y(j),0 ]  -- helpful for 2-D problems */
	std::vector<double>& operator()( int i, int j );  
	/*! access the density vector at [x,y,z](n) */
	std::vector<double>& operator()( int n );  
	
	std::vector<gradient>& gradient_vector(int i, int j, int k); 
	std::vector<gradient>& gradient_vector(int i, int j ); 
	std::vector<gradient>& gradient_vector(int n );  
	
	std::vector<gradient>& nearest_gradient_vector( std::vector<double>& position ); 

	void compute_all_gradient_vectors( void ); 
	void compute_gradient_vector( int n );  
	void reset_all_gradient_vectors( void ); 
	
	/*! access the density vector at  [ X(i),Y(j),Z(k) ] */
	std::vector<double>& density_vector( int i, int j, int k ); 
	/*! access the density vector at  [ X(i),Y(j),0 ]  -- helpful for 2-D problems */
	std::vector<double>& density_vector( int i, int j ); 
	/*! access the density vector at [x,y,z](n) */
	std::vector<double>& density_vector( int n ); 

	/*! advance the diffusion-decay solver by dt time */
	void simulate_diffusion_decay( double dt ); 
	
	/*! advance the source/sink solver by dt time */
	void simulate_bulk_sources_and_sinks( double dt ); 
	
	// use the supplied list of cells
	void simulate_cell_sources_and_sinks( std::vector<Basic_Agent*>& basic_agent_list , double dt ); 
	// use the global list of cells
	void simulate_cell_sources_and_sinks( double dt );

	/*! GPU-resident combined step: run one diffusion-decay step and one cell
	    secretion/uptake step on the device without moving the field back to the
	    host in between. Requires diffusion_decay_solver ==
	    diffusion_decay_solver__constant_coefficients_LOD_3D_GPU. The (small)
	    per-cell batch is packed from all_basic_agents each call; the field stays
	    resident and is synced to the host lazily on the next host read.
	    Numerically identical to simulate_diffusion_decay(dt) followed by
	    simulate_cell_sources_and_sinks(dt). */
	void simulate_diffusion_and_secretion_gpu( double dt );
	// Opaque device-field handle (BioFVM::gpu_field*), owned by the GPU solver;
	// shared between the diffusion solve and the secretion kernel. null = none.
	void* gpu_field_handle = nullptr;

	void display_information( std::ostream& os );
	
	void add_dirichlet_node( int voxel_index, std::vector<double>& value ); 
	void update_dirichlet_node( int voxel_index , std::vector<double>& new_value ); 
	void update_dirichlet_node( int voxel_index , int substrate_index , double new_value );
	void remove_dirichlet_node( int voxel_index ); 
	void apply_dirichlet_conditions( void ); 

	// set for ALL Dirichlet nodes -- 1.7.0
	void set_substrate_dirichlet_activation( int substrate_index , bool new_value );  
	// not quite as relevant as it used to be ?? -- 1.7.0 
	bool get_substrate_dirichlet_activation( int substrate_index );   
	
	// new functions for finer-grained control of Dirichlet conditions -- 1.7.0
	void set_substrate_dirichlet_activation( int substrate_index , int index, bool new_value );  
	void set_substrate_dirichlet_activation( int index, std::vector<bool>& new_value ); 
	bool get_substrate_dirichlet_activation( int substrate_index, int index );  

    double get_substrate_dirichlet_value( int substrate_index, int index );
	
	bool& is_dirichlet_node( int voxel_index ); 

	friend void diffusion_decay_solver__constant_coefficients_explicit( Microenvironment& S, double dt ); 
	friend void diffusion_decay_solver__constant_coefficients_explicit_uniform_mesh( Microenvironment& S, double dt ); 

	friend void diffusion_decay_solver__constant_coefficients_LOD_3D( Microenvironment& S, double dt );
	friend void diffusion_decay_solver__constant_coefficients_LOD_3D_GPU( Microenvironment& S, double dt );
	friend gpu_field* gpu_ensure_field( Microenvironment& S );
	friend void diffusion_decay_solver__constant_coefficients_LOD_2D( Microenvironment& S, double dt );
	friend void diffusion_decay_solver__constant_coefficients_LOD_1D( Microenvironment& S, double dt ); 
	friend void diffusion_decay_solver__constant_coefficients_spectral_2D( Microenvironment& S, double dt );
	
	friend void diffusion_decay_explicit_uniform_rates( Microenvironment& M, double dt );
	
	void write_to_matlab( std::string filename );
	void write_mesh_to_matlab( std::string filename ); // not yet written 
	void write_densities_to_matlab( std::string filename ); // not yet written 
	
	void write_to_xml( std::string xml_filename , std::string data_filename ); // not yet written
	void read_from_matlab( std::string filename ); // not yet written 
	void read_from_xml( std::string filename ); // not yet written 
};

extern void diffusion_decay_solver__constant_coefficients_explicit( Microenvironment& S, double dt ); 
extern void diffusion_decay_solver__constant_coefficients_explicit_uniform_mesh( Microenvironment& S, double dt ); 

extern void diffusion_decay_solver__variable_coefficients_explicit( Microenvironment& S, double dt ); 
extern void diffusion_decay_solver__variable_coefficients_explicit_uniform_mesh( Microenvironment& S, double dt ); 


extern void diffusion_decay_solver__constant_coefficients_LOD_3D( Microenvironment& S, double dt ); 
extern void diffusion_decay_solver__constant_coefficients_LOD_2D( Microenvironment& S, double dt ); 
extern void diffusion_decay_solver__constant_coefficients_LOD_1D( Microenvironment& S, double dt ); 
extern void diffusion_decay_solver__constant_coefficients_spectral_2D( Microenvironment& S, double dt ); // exact DCT step, see BioFVM_diffusion_spectral.cpp


extern void diffusion_decay_solver__variable_coefficients_LOD_3D( Microenvironment& S, double dt ); 
extern void diffusion_decay_solver__variable_coefficients_LOD_2D( Microenvironment& S, double dt ); 

extern void diffusion_decay_source_sink_solver__constant_coefficients_LOD_3D( Microenvironment& S, double dt );

void zero_function( std::vector<double>& position, std::vector<double>& input , std::vector<double>* destination );
void one_function( std::vector<double>& position, std::vector<double>& input , std::vector<double>* destination );

void zero_function( Microenvironment* pMicroenvironment, int voxel_index, std::vector<double>* write_destination );
void one_function( Microenvironment* pMicroenvironment, int voxel_index, std::vector<double>* write_destination );

void set_default_microenvironment( Microenvironment* M );
Microenvironment* get_default_microenvironment( void ); 

class Microenvironment_Options
{
 private:
 
 public: 
	Microenvironment* pMicroenvironment;
	std::string name; 
 
	std::string time_units; 
	std::string spatial_units; 
	double dx;
	double dy; 
	double dz; 
	
	bool outer_Dirichlet_conditions; 
	std::vector<double> Dirichlet_condition_vector; 
	std::vector<bool> Dirichlet_activation_vector; 
	
	/* new in PhysiCell 1.7.0 to enable setting Dirichlet conditions 
	   on a boundary-by-boundary basis */
	std::vector<bool> Dirichlet_all; 
	
//	std::vector<bool> Dirichlet_interior; 
	std::vector<bool> Dirichlet_xmin; 
	std::vector<bool> Dirichlet_xmax; 
	std::vector<bool> Dirichlet_ymin; 
	std::vector<bool> Dirichlet_ymax; 
	std::vector<bool> Dirichlet_zmin; 
	std::vector<bool> Dirichlet_zmax; 

	std::vector<double> Dirichlet_xmin_values; 
	std::vector<double> Dirichlet_xmax_values; 
	std::vector<double> Dirichlet_ymin_values; 
	std::vector<double> Dirichlet_ymax_values; 
	std::vector<double> Dirichlet_zmin_values; 
	std::vector<double> Dirichlet_zmax_values; 
	
	std::vector<double> initial_condition_vector; 

	bool initial_condition_from_file_enabled;
	std::string initial_condition_file_type;
	std::string initial_condition_file;
	
	bool simulate_2D; 
	std::vector<double> X_range; 
	std::vector<double> Y_range; 
	std::vector<double> Z_range; 
	
	Microenvironment_Options(); 
	
	bool calculate_gradients; 
	
	bool use_oxygen_as_first_field;
	
	bool track_internalized_substrates_in_each_agent; 	
};

extern Microenvironment_Options default_microenvironment_options; 
extern Microenvironment microenvironment;

void initialize_microenvironment( void );
void set_microenvironment_initial_condition( void );

void load_initial_conditions_from_matlab( std::string filename );
void load_initial_conditions_from_csv( std::string filename );
void get_row_from_substrate_initial_condition_csv(std::vector<int> &voxel_set, const std::string line, const std::vector<int> substrate_indices, const bool header_provided);
};

#endif
