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

#include "BioFVM_microenvironment.h"
#include "BioFVM_solvers.h"
#include "BioFVM_diffusion_cuda.h"
#include "BioFVM_diffusion_spectral.h"
#include "BioFVM_diffusion_cn_adi.h"
#include "BioFVM_vector.h"
#include <cmath>
#include <cstdlib>
#ifdef BIOFVM_PROFILE_PACK
#include <chrono>
#include <cstdio>
long long _pack_ns = 0, _solve_ns = 0, _unpack_ns = 0;
namespace { struct _PackProfReport { ~_PackProfReport() {
	double p=_pack_ns*1e-9, s=_solve_ns*1e-9, u=_unpack_ns*1e-9, t=p+s+u;
	if(t>0) std::fprintf(stderr,
		"\n[PROFILE_PACK] diffusion total=%.2fs  pack=%.2fs (%.1f%%)  solve=%.2fs (%.1f%%)  unpack=%.2fs (%.1f%%)\n",
		t,p,100*p/t,s,100*s/t,u,100*u/t);
} } _pack_prof_report_instance; }
#endif

#include "BioFVM_basic_agent.h"

namespace BioFVM{

extern std::string BioFVM_version; 
extern std::string BioFVM_URL; 

Microenvironment* default_microenvironment = NULL; 

void set_default_microenvironment( Microenvironment* M )
{ default_microenvironment = M; }
Microenvironment* get_default_microenvironment( void )
{ return default_microenvironment; }

void zero_function( std::vector<double>& position, std::vector<double>& input , std::vector<double>* write_destination )
{
	for( unsigned int i=0 ; i < write_destination->size() ; i++ )
	{ (*write_destination)[i] = 0.0; }
	return; 
}

void one_function( std::vector<double>& position, std::vector<double>& input , std::vector<double>* write_destination )
{
	for( unsigned int i=0 ; i < write_destination->size() ; i++ )
	{ (*write_destination)[i] = 1.0; }
	return; 
}

void zero_function( Microenvironment* pMicroenvironment, int voxel_index, std::vector<double>* write_destination ) 
{
	for( unsigned int i=0 ; i < write_destination->size() ; i++ )
	{ (*write_destination)[i] = 0.0; }
	return; 
}

void one_function( Microenvironment* pMicroenvironment, int voxel_index, std::vector<double>* write_destination )
{
	for( unsigned int i=0 ; i < write_destination->size() ; i++ )
	{ (*write_destination)[i] = 1.0; }
	return; 
}

void empty_diffusion_solver( Microenvironment& S, double dt )
{
	static bool setup_done = false; 
	if( !setup_done )
	{
		std::cout << "Using the empty diffusion solver ... " << std::endl; 
		setup_done = true; 
	}

	return; 
}

Microenvironment::Microenvironment()
{	
	name = "unnamed"; 
	spatial_units = "none"; 
	time_units = "none";
	
	bulk_source_sink_solver_setup_done = false; 
	thomas_setup_done = false; 
	diffusion_solver_setup_done = false; 
	dirichlet_list_dirty = true;
	dirichlet_list_nv = 0;

	diffusion_decay_solver = empty_diffusion_solver;
	diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_3D; 

	dirichlet_list_dirty = true;
	mesh.resize(1,1,1); 
	
	one.resize( 1 , 1.0 ); 
	zero.resize( 1 , 0.0 );
	
	temporary_density_vectors1.resize( mesh.voxels.size() , zero );
	temporary_density_vectors2.resize( mesh.voxels.size() , zero );
	p_density_vectors = &temporary_density_vectors1;

	soa_density1.assign( mesh.voxels.size() * zero.size(), 0.0 );
	soa_density2.assign( mesh.voxels.size() * zero.size(), 0.0 );
	soa_p   = soa_density1.data();
	soa_old = soa_density2.data();
	soa_is_authoritative = false;
	aos_dirty = false;
	soa_dirty = false;

	gradient_vectors.resize( mesh.voxels.size() );
	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		gradient_vectors[k].resize( 1 ); 
		(gradient_vectors[k])[0].resize( 3, 0.0 );
	}
	gradient_vector_computed.resize( mesh.voxels.size() , false ); 

	bulk_supply_rate_function = zero_function; 
	bulk_supply_target_densities_function = zero_function; 
	bulk_uptake_rate_function = zero_function; 

	density_names.assign( 1 , "unnamed" ); 
	density_units.assign( 1 , "none" ); 

	diffusion_coefficients.assign( number_of_densities() , 0.0 ); 
	decay_rates.assign( number_of_densities() , 0.0 ); 
	
	one_half = one; 
	one_half *= 0.5; 
	
	one_third = one; 
	one_third /= 3.0;

	dirichlet_value_vectors.assign( mesh.voxels.size(), one ); 
	dirichlet_activation_vector.assign( 1 , false );
	
	dirichlet_activation_vectors.assign( 1 , dirichlet_activation_vector ); 
	
	default_microenvironment_options.Dirichlet_all.assign( 1 , true ); 
	default_microenvironment_options.Dirichlet_xmin.assign( 1 , false ); 
	default_microenvironment_options.Dirichlet_xmax.assign( 1 , false ); 
	default_microenvironment_options.Dirichlet_ymin.assign( 1 , false ); 
	default_microenvironment_options.Dirichlet_ymax.assign( 1 , false ); 
	default_microenvironment_options.Dirichlet_zmin.assign( 1 , false ); 
	default_microenvironment_options.Dirichlet_zmax.assign( 1 , false ); 
	
	default_microenvironment_options.Dirichlet_xmin_values.assign( 1 , 1.0 ); 
	default_microenvironment_options.Dirichlet_xmax_values.assign( 1 , 1.0 ); 
	default_microenvironment_options.Dirichlet_ymin_values.assign( 1 , 1.0 ); 
	default_microenvironment_options.Dirichlet_ymax_values.assign( 1 , 1.0 ); 
	default_microenvironment_options.Dirichlet_zmin_values.assign( 1 , 1.0 ); 
	default_microenvironment_options.Dirichlet_zmax_values.assign( 1 , 1.0 ); 
	
	if(default_microenvironment==NULL)
	{ default_microenvironment=this; }

	return; 
}

Microenvironment::Microenvironment(std::string name)
{	
	Microenvironment();
	this->name=name;
	
	return; 
}

void Microenvironment::add_dirichlet_node( int voxel_index, std::vector<double>& value )
{
	mesh.voxels[voxel_index].is_Dirichlet=true; dirichlet_list_dirty = true;
	/*
	dirichlet_indices.push_back( voxel_index );
	dirichlet_value_vectors.push_back( value ); 
	*/
	
	dirichlet_value_vectors[voxel_index] = value; // .assign( mesh.voxels.size(), one ); 
	
	return; 
}

void Microenvironment::update_dirichlet_node( int voxel_index , std::vector<double>& new_value )
{
	mesh.voxels[voxel_index].is_Dirichlet = true;  dirichlet_list_dirty = true;
	dirichlet_value_vectors[voxel_index] = new_value; 
	
	return; 
}

void Microenvironment::update_dirichlet_node( int voxel_index , int substrate_index , double new_value )
{
	mesh.voxels[voxel_index].is_Dirichlet = true;  dirichlet_list_dirty = true;
	dirichlet_value_vectors[voxel_index][substrate_index] = new_value; 
	
	dirichlet_activation_vectors[voxel_index][substrate_index] = true; 

	return; 
}

void Microenvironment::remove_dirichlet_node( int voxel_index )
{
	mesh.voxels[voxel_index].is_Dirichlet = false;  dirichlet_list_dirty = true;
	
	return; 
}

bool& Microenvironment::is_dirichlet_node( int voxel_index )
{
	dirichlet_list_dirty = true; // returns a writable reference: assume the caller may flip it
	return mesh.voxels[voxel_index].is_Dirichlet; 
}

void Microenvironment::set_substrate_dirichlet_activation( int substrate_index , bool new_value )
{
	dirichlet_activation_vector[substrate_index] = new_value; 
	
	for( int n = 0 ; n < mesh.voxels.size() ; n++ )
	{ dirichlet_activation_vectors[n][substrate_index] = new_value; }
	
	return; 
}

void Microenvironment::set_substrate_dirichlet_activation( int index, std::vector<bool>& new_value )
{
	dirichlet_activation_vectors[index] = new_value; 
	return; 
}


bool Microenvironment::get_substrate_dirichlet_activation( int substrate_index )
{
	return dirichlet_activation_vector[substrate_index]; 
}

// TODO? fix confusing swapped usage of args
double Microenvironment::get_substrate_dirichlet_value( int substrate_index, int index )
{ 
	return dirichlet_value_vectors[index][substrate_index];
}  

// new functions for finer-grained control of Dirichlet conditions -- 1.7.0

void Microenvironment::set_substrate_dirichlet_activation( int substrate_index , int index, bool new_value )
{
	dirichlet_activation_vectors[index][substrate_index] = new_value; 
	return; 
}

bool Microenvironment::get_substrate_dirichlet_activation( int substrate_index, int index )
{ return dirichlet_activation_vectors[index][substrate_index]; }


void Microenvironment::apply_dirichlet_conditions( void )
{
	/*
	#pragma omp parallel for 
	for( unsigned int i=0 ; i < dirichlet_indices.size() ; i++ )
	{ density_vector( dirichlet_indices[i] ) = dirichlet_value_vectors[i]; }
	*/

	// Visit only the Dirichlet voxels. The list is rebuilt after any call that can change
	// which voxels are Dirichlet (add/update/remove/is_dirichlet_node, mesh resize).
	// Before, every call scanned all mesh.voxels (a ~56-byte struct each), three times per
	// LOD_2D step: ~6.6% of all instructions on a 63x63 grid with NO Dirichlet node at all.
	// Activation flags and values are still read live, as before. Not thread-safe to
	// rebuild concurrently: called from serial code only (between parallel regions).
	const unsigned int nv_d = mesh.voxels.size();
	if( dirichlet_list_dirty || dirichlet_list_nv != nv_d )
	{
		dirichlet_voxel_list.clear();
		for( unsigned int i=0 ; i < nv_d ; i++ )
		{ if( mesh.voxels[i].is_Dirichlet == true ) { dirichlet_voxel_list.push_back( i ); } }
		dirichlet_list_dirty = false;
		dirichlet_list_nv = nv_d;
	}
	const unsigned int nd_d = dirichlet_voxel_list.size();
	if( nd_d == 0 ) { return; }

	const unsigned int ns_d = number_of_densities();
	#pragma omp parallel for if( nd_d > 256 )
	for( unsigned int q=0 ; q < nd_d ; q++ )
	{
		const unsigned int i = dirichlet_voxel_list[q];
		for( unsigned int j=0; j < ns_d; j++ )
		{
			if( dirichlet_activation_vectors[i][j] == true )
			{
				const double val = dirichlet_value_vectors[i][j];
				// Write both raw buffers directly. Do NOT go through the density_vector()
				// accessor here: it triggers lazy SoA<->AoS sync, which is illegal inside
				// this parallel region and mid-solve (nested parallelism + state corruption).
				(*p_density_vectors)[i][j] = val;
				if( soa_p ) soa_p[j * nv_d + i] = val;
			}
		}
	}
	return; 
}

void Microenvironment::resize_voxels( int new_number_of_voxes )
{
	if( mesh.Cartesian_mesh == true )
	{
		std::cout << "Error: only use Microenvironment::" << __FUNCTION__ << " as a fall-back for non-Cartesian meshes." << std::endl
				  << "\tUse one of the Microenvironment::resize_space() functions instead. Ignoring directive." << std::endl; 
		return; 
	}
	
	dirichlet_list_dirty = true;
	mesh.voxels.resize( new_number_of_voxes ); 
	
	temporary_density_vectors1.resize( mesh.voxels.size() , zero ); 
	temporary_density_vectors2.resize( mesh.voxels.size() , zero ); 
		
	gradient_vectors.resize( mesh.voxels.size() ); 
	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		gradient_vectors[k].resize( number_of_densities() ); 
		for( unsigned int i=0 ; i < number_of_densities() ; i++ )
		{
			(gradient_vectors[k])[i].resize( 3, 0.0 );
		}
	}
	gradient_vector_computed.resize( mesh.voxels.size() , false ); 	
	
	dirichlet_value_vectors.assign( mesh.voxels.size(), one ); 

	dirichlet_activation_vectors.assign( mesh.voxels.size() , dirichlet_activation_vector );

	resize_soa_buffers();

	return;
}


void Microenvironment::resize_soa_buffers( void )
{
	const unsigned int n = mesh.voxels.size() * number_of_densities();
	soa_density1.assign( n, 0.0 );
	soa_density2.assign( n, 0.0 );
	soa_p   = soa_density1.data();
	soa_old = soa_density2.data();
	soa_is_authoritative = false;
	// SoA was just re-zeroed but AoS may hold real densities (resize preserves AoS);
	// treat AoS as the source of truth so the next solve re-packs it.
	aos_dirty = true;
	soa_dirty = false;
}

void Microenvironment::resize_space( int x_nodes, int y_nodes, int z_nodes )
{
	dirichlet_list_dirty = true;
	mesh.resize( x_nodes, y_nodes , z_nodes );

	temporary_density_vectors1.assign( mesh.voxels.size() , zero );
	temporary_density_vectors2.assign( mesh.voxels.size() , zero );
	resize_soa_buffers();
		
	gradient_vectors.resize( mesh.voxels.size() ); 
	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		gradient_vectors[k].resize( number_of_densities() ); 
		for( unsigned int i=0 ; i < number_of_densities() ; i++ )
		{
			(gradient_vectors[k])[i].resize( 3, 0.0 );
		}
	}
	gradient_vector_computed.resize( mesh.voxels.size() , false ); 	
	
	dirichlet_value_vectors.assign( mesh.voxels.size(), one ); 
	
	dirichlet_activation_vectors.assign( mesh.voxels.size() , dirichlet_activation_vector ); 
	
	return;  
}

void Microenvironment::resize_space( double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , int x_nodes, int y_nodes, int z_nodes )
{
	dirichlet_list_dirty = true;
	mesh.resize( x_start, x_end, y_start, y_end, z_start, z_end, x_nodes, y_nodes , z_nodes  );

	temporary_density_vectors1.assign( mesh.voxels.size() , zero );
	temporary_density_vectors2.assign( mesh.voxels.size() , zero );
	resize_soa_buffers();
	
	gradient_vectors.resize( mesh.voxels.size() ); 
	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		gradient_vectors[k].resize( number_of_densities() ); 
		for( unsigned int i=0 ; i < number_of_densities() ; i++ )
		{
			(gradient_vectors[k])[i].resize( 3, 0.0 );
		}
	}
	gradient_vector_computed.resize( mesh.voxels.size() , false ); 	

	dirichlet_value_vectors.assign( mesh.voxels.size(), one ); 
	
	dirichlet_activation_vectors.assign( mesh.voxels.size() , dirichlet_activation_vector ); 	
	
	return;  
}

void Microenvironment::resize_space( double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , double dx_new , double dy_new , double dz_new )
{
	dirichlet_list_dirty = true;
	mesh.resize( x_start, x_end, y_start, y_end, z_start, z_end,  dx_new , dy_new , dz_new );

	temporary_density_vectors1.assign( mesh.voxels.size() , zero );
	temporary_density_vectors2.assign( mesh.voxels.size() , zero );
	resize_soa_buffers();
	
	gradient_vectors.resize( mesh.voxels.size() ); 
	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		gradient_vectors[k].resize( number_of_densities() ); 
		for( unsigned int i=0 ; i < number_of_densities() ; i++ )
		{
			(gradient_vectors[k])[i].resize( 3, 0.0 );
		}
	}
	gradient_vector_computed.resize( mesh.voxels.size() , false ); 	
	
	dirichlet_value_vectors.assign( mesh.voxels.size(), one ); 

	dirichlet_activation_vectors.assign( mesh.voxels.size() , dirichlet_activation_vector ); 
	
	return;  
}

void Microenvironment::resize_space_uniform( double x_start, double x_end, double y_start, double y_end, double z_start, double z_end , double dx_new )
{
 return resize_space( x_start, x_end, y_start, y_end, z_start, z_end , dx_new , dx_new, dx_new ); 
}

void Microenvironment::resize_densities( int new_size )
{
	zero.assign( new_size, 0.0 ); 
	one.assign( new_size , 1.0 );

	temporary_density_vectors1.assign( mesh.voxels.size() , zero );
	temporary_density_vectors2.assign( mesh.voxels.size() , zero );
	resize_soa_buffers();

	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		gradient_vectors[k].resize( number_of_densities() );
		for( unsigned int i=0 ; i < number_of_densities() ; i++ )
		{
			(gradient_vectors[k])[i].resize( 3, 0.0 );
		}
	}
	gradient_vector_computed.resize( mesh.voxels.size() , false );

	diffusion_coefficients.assign( new_size , 0.0 ); 
	decay_rates.assign( new_size , 0.0 ); 

	density_names.assign( new_size, "unnamed" ); 
	density_units.assign( new_size , "none" ); 

	one_half = one; 
	one_half *= 0.5; 
	
	one_third = one; 
	one_third /= 3.0; 
	
	dirichlet_value_vectors.assign( mesh.voxels.size(), one ); 
	dirichlet_activation_vector.assign( new_size, false );

	dirichlet_activation_vectors.assign( mesh.voxels.size(), dirichlet_activation_vector ); 

	default_microenvironment_options.Dirichlet_condition_vector.assign( new_size , 1.0 );  
	default_microenvironment_options.Dirichlet_activation_vector.assign( new_size, false );
	
	default_microenvironment_options.initial_condition_vector.assign( new_size , 1.0 ); 
	
	default_microenvironment_options.Dirichlet_all.assign( new_size , true ); 
//	default_microenvironment_options.Dirichlet_interior.assign( new_size, true );
	default_microenvironment_options.Dirichlet_xmin.assign( new_size , false ); 
	default_microenvironment_options.Dirichlet_xmax.assign( new_size , false ); 
	default_microenvironment_options.Dirichlet_ymin.assign( new_size , false ); 
	default_microenvironment_options.Dirichlet_ymax.assign( new_size , false ); 
	default_microenvironment_options.Dirichlet_zmin.assign( new_size , false ); 
	default_microenvironment_options.Dirichlet_zmax.assign( new_size , false ); 
	
	default_microenvironment_options.Dirichlet_xmin_values.assign( new_size , 1.0 ); 
	default_microenvironment_options.Dirichlet_xmax_values.assign( new_size , 1.0 ); 
	default_microenvironment_options.Dirichlet_ymin_values.assign( new_size , 1.0 ); 
	default_microenvironment_options.Dirichlet_ymax_values.assign( new_size , 1.0 ); 
	default_microenvironment_options.Dirichlet_zmin_values.assign( new_size , 1.0 ); 
	default_microenvironment_options.Dirichlet_zmax_values.assign( new_size , 1.0 ); 

	return; 
}

void Microenvironment::add_density( void )
{
	// fix in PhysiCell preview November 2017 
	// default_microenvironment_options.use_oxygen_as_first_field = false; 
	return add_density( "unnamed" , "none" );
}

void Microenvironment::add_density( std::string name , std::string units )
{
	// fix in PhysiCell preview November 2017 
	// default_microenvironment_options.use_oxygen_as_first_field = false; 
	return add_density( name , units , 0.0 , 0.0 );
}

void Microenvironment::add_density( std::string name , std::string units, double diffusion_constant, double decay_rate )
{
	// check if density exist
	if ( find_density_index( name ) != -1 )
	{
		std::cout << "ERROR: density named " << name << " already exists. You probably want your substrates all have unique names!" << std::endl;
		exit(-1); 
	}
	
	// update 1, 0 
	zero.push_back( 0.0 ); 
	one.push_back( 1.0 );
	
	// update units
	density_names.push_back( name ); 
	density_units.push_back( units ); 

	// update coefficients 
	diffusion_coefficients.push_back( diffusion_constant ); 
	decay_rates.push_back( decay_rate ); 
	
	// update sources and such 
	for( unsigned int i=0; i < temporary_density_vectors1.size() ; i++ )
	{
		temporary_density_vectors1[i].push_back( 0.0 ); 
		temporary_density_vectors2[i].push_back( 0.0 ); 
	}

	// resize the gradient data structures 
	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		gradient_vectors[k].resize( number_of_densities() ); 
		for( unsigned int i=0 ; i < number_of_densities() ; i++ )
		{
			(gradient_vectors[k])[i].resize( 3, 0.0 );
		}
	}
	gradient_vector_computed.resize( mesh.voxels.size() , false ); 	

	one_half = one; 
	one_half *= 0.5; 
	
	one_third = one; 
	one_third /= 3.0; 
	
	dirichlet_value_vectors.assign( mesh.voxels.size(), one ); 
	dirichlet_activation_vector.push_back( false ); 
	dirichlet_activation_vectors.assign( mesh.voxels.size(), dirichlet_activation_vector ); 
	
	// fix in PhysiCell preview November 2017 
	default_microenvironment_options.Dirichlet_condition_vector.push_back( 1.0 ); // = one; 
	default_microenvironment_options.Dirichlet_activation_vector.push_back( false ); // assign( number_of_densities(), false ); 
	
	default_microenvironment_options.initial_condition_vector.push_back( 1.0 ); 
	
	default_microenvironment_options.Dirichlet_all.push_back( true ); 
//	default_microenvironment_options.Dirichlet_interior.push_back( true ); 
	default_microenvironment_options.Dirichlet_xmin.push_back( false ); 
	default_microenvironment_options.Dirichlet_xmax.push_back( false ); 
	default_microenvironment_options.Dirichlet_ymin.push_back( false ); 
	default_microenvironment_options.Dirichlet_ymax.push_back( false ); 
	default_microenvironment_options.Dirichlet_zmin.push_back( false ); 
	default_microenvironment_options.Dirichlet_zmax.push_back( false ); 
	
	default_microenvironment_options.Dirichlet_xmin_values.push_back( 1.0 );
	default_microenvironment_options.Dirichlet_xmax_values.push_back( 1.0 );
	default_microenvironment_options.Dirichlet_ymin_values.push_back( 1.0 );
	default_microenvironment_options.Dirichlet_ymax_values.push_back( 1.0 );
	default_microenvironment_options.Dirichlet_zmin_values.push_back( 1.0 );
	default_microenvironment_options.Dirichlet_zmax_values.push_back( 1.0 );

	// SoA buffer must grow to match the new substrate count
	resize_soa_buffers();

	return;
}

int Microenvironment::find_density_index( std::string name )
{
	for( unsigned int i=0; i < density_names.size() ; i++ )
	{
		if( density_names[i] == name )
		{ return i; }
	}
	return -1; 
}

void Microenvironment::set_density( int index , std::string name , std::string units )
{
	// fix in PhysiCell preview November 2017 
	if( index == 0 )
	{ default_microenvironment_options.use_oxygen_as_first_field = false; }
	
	density_names[index] = name; 
	density_units[index] = units; 
	return; 
}

void Microenvironment::set_density( int index , std::string name , std::string units , double diffusion_constant , double decay_rate )
{
	// fix in PhysiCell preview November 2017 
	if( index == 0 )
	{ default_microenvironment_options.use_oxygen_as_first_field = false; }
	
	density_names[index] = name; 
	density_units[index] = units; 
	
	diffusion_coefficients[index] = diffusion_constant; 
	decay_rates[index] = decay_rate;	
	return; 
}

int Microenvironment::voxel_index( int i, int j, int k )
{ return mesh.voxel_index(i,j,k) ; }

std::vector<unsigned int> Microenvironment::cartesian_indices( int n )
{ return mesh.cartesian_indices( n ); }

int Microenvironment::nearest_voxel_index( std::vector<double>& position )
{ return mesh.nearest_voxel_index( position ); }

Voxel& Microenvironment::voxels( int voxel_index )
{ return mesh.voxels[voxel_index]; }

std::vector<unsigned int> Microenvironment::nearest_cartesian_indices( std::vector<double>& position )
{ return mesh.nearest_cartesian_indices( position ); }
 
Voxel& Microenvironment::nearest_voxel( std::vector<double>& position )
{ return mesh.nearest_voxel( position ); }

// NOTE on lazy sync: these accessors expose the AoS buffer. Before handing out a
// reference we flush any pending SoA results into AoS (sync_aos_from_soa_if_dirty).
// Because that call clears soa_dirty, repeated accessor calls within the same step
// do the unpack at most once. Accessors that may be WRITTEN through additionally set
// aos_dirty so the next diffusion solve re-packs the external write into SoA.
std::vector<double>& Microenvironment::nearest_density_vector( std::vector<double>& position )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ mesh.nearest_voxel_index( position ) ]; }

std::vector<double>& Microenvironment::nearest_density_vector( int voxel_index )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ voxel_index ]; }

std::vector<double>& Microenvironment::operator()( int i, int j, int k )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ voxel_index(i,j,k) ]; }

std::vector<double>& Microenvironment::operator()( int i, int j )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ voxel_index(i,j,0) ]; }

std::vector<double>& Microenvironment::operator()( int n )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ n ]; }

std::vector<double>& Microenvironment::density_vector( int i, int j, int k )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ voxel_index(i,j,k) ]; }

std::vector<double>& Microenvironment::density_vector( int i, int j )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ voxel_index(i,j,0) ]; }

std::vector<double>& Microenvironment::density_vector( int n )
{ sync_aos_from_soa_if_dirty(); aos_dirty = true; return (*p_density_vectors)[ n ]; }

// AoS -> SoA: density[substrate * n_voxels + voxel] = p_density_vectors[voxel][substrate]
// Download the resident device field into soa_p exactly when a host SoA access is
// about to happen, then drop residency. This is the single point that turns the
// per-step field transfer into an on-demand one: between consecutive GPU steps no
// host reads occur, so no download happens.
void Microenvironment::sync_soa_from_gpu_if_resident( void )
{
	if( !gpu_resident )
		return;
	if( gpu_field_handle != nullptr )
		gpu_download( (gpu_field*)gpu_field_handle, soa_p );
	gpu_resident = false;
}

void Microenvironment::pack_to_soa( void )
{
	const unsigned int nv = mesh.voxels.size();
	const unsigned int ns = number_of_densities();
	if( soa_density1.size() < ns * nv )
	{
		std::cerr << "BioFVM ERROR: SoA buffer too small in pack_to_soa(). "
		          << "size=" << soa_density1.size() << " needed=" << ns*nv
		          << ". Call resize_soa_buffers() after changing mesh or substrates." << std::endl;
		exit(-1);
	}
	// Substrate-parallel: SoA write dst[v] is contiguous (stride-1), AoS read is strided.
	// This direction favors the contiguous SoA store.
	const auto& src = *p_density_vectors;
	#pragma omp parallel for
	for( unsigned int s = 0; s < ns; s++ )
	{
		double* __restrict__ dst = soa_p + s * nv;
		for( unsigned int v = 0; v < nv; v++ )
			dst[v] = src[v][s];
	}
}

// SoA -> AoS: p_density_vectors[voxel][substrate] = density[substrate * n_voxels + voxel]
void Microenvironment::unpack_from_soa( void )
{
	// If the device holds the authoritative field, refresh soa_p from it first.
	sync_soa_from_gpu_if_resident();
	const unsigned int nv = mesh.voxels.size();
	const unsigned int ns = number_of_densities();
	if( soa_density1.size() < ns * nv )
	{
		std::cerr << "BioFVM ERROR: SoA buffer too small in unpack_from_soa(). "
		          << "size=" << soa_density1.size() << " needed=" << ns*nv << std::endl;
		exit(-1);
	}
	// Parallelize over voxels (nv >> ns) for better load balance.
	// SoA read is strided by nv; AoS write dst[v] is a contiguous ns-element vector.
	auto& dst = *p_density_vectors;
	const double* __restrict__ soa = soa_p;
	#pragma omp parallel for schedule(static)
	for( unsigned int v = 0; v < nv; v++ )
	{
		double* __restrict__ row = dst[v].data();
		for( unsigned int s = 0; s < ns; s++ )
			row[s] = soa[s * nv + v];
	}
}

void Microenvironment::sync_to_aos_if_needed( void )
{
	if( soa_is_authoritative )
		unpack_from_soa();
}

// Lazy sync: pack AoS->SoA only if AoS has unflushed writes (e.g. external dose, dirichlet, init).
void Microenvironment::sync_soa_from_aos_if_dirty( void )
{
	if( aos_dirty )
	{
		pack_to_soa();
		aos_dirty = false;
	}
}

// Lazy sync: unpack SoA->AoS only if SoA has unflushed results (after a diffusion solve / SoA secretion).
// Also unpacks when the device field is resident (authoritative on the GPU): unpack_from_soa()
// pulls it down first via sync_soa_from_gpu_if_resident().
void Microenvironment::sync_aos_from_soa_if_dirty( void )
{
	if( soa_dirty || gpu_resident )
	{
		unpack_from_soa();
		soa_dirty = false;
	}
}

void Microenvironment::simulate_diffusion_decay( double dt )
{
	if( diffusion_decay_solver )
	{
#ifdef BIOFVM_PROFILE_PACK
		auto _t0 = std::chrono::high_resolution_clock::now();
		pack_to_soa();
		auto _t1 = std::chrono::high_resolution_clock::now();
		diffusion_decay_solver( *this, dt );
		auto _t2 = std::chrono::high_resolution_clock::now();
		unpack_from_soa();
		auto _t3 = std::chrono::high_resolution_clock::now();
		_pack_ns   += std::chrono::duration_cast<std::chrono::nanoseconds>(_t1-_t0).count();
		_solve_ns  += std::chrono::duration_cast<std::chrono::nanoseconds>(_t2-_t1).count();
		_unpack_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(_t3-_t2).count();
#else
		// SoA is authoritative across diffusion steps: secretion reads/writes SoA directly,
		// so we neither pack before nor unpack after the solve. The only time we pack is when
		// an external AoS write occurred (aos_dirty: dose, dirichlet, init) — handled lazily.
		// After the solve, SoA holds the result; soa_dirty defers the single AoS unpack to the
		// next genuine AoS reader (sensing on the phenotype cadence, or file I/O).
		sync_soa_from_aos_if_dirty();
		// BIOFVM_CELL_STEP=*_strang: first half of the cell source/sink step; the cell
		// update applies the second half after the solve, so each step is C(dt/2) D(dt) C(dt/2).
		if( Basic_Agent::cell_step_is_strang() )
		{
			for( Basic_Agent* a : all_basic_agents ) { a->simulate_secretion_and_uptake( this, dt ); }
		}
		diffusion_decay_solver( *this, dt );
		soa_is_authoritative = true;
		soa_dirty = true;
#endif
	}
	else
	{
		std::cout << "Warning: diffusion-reaction-source/sink solver not set for Microenvironment object at " << this << ". Nothing happened!" << std::endl;
		std::cout << "   Consider using Microenvironment::auto_choose_diffusion_decay_solver(void) ... " << std::endl
		<< std::endl;
	}
	return;
}

void Microenvironment::auto_choose_diffusion_decay_solver( void )
{
	// set the safest choice 
	diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_explicit; 

	std::cout << "Warning: auto-selection of diffusion-decay-source/sink solver not fully implemented!" << std::endl;

 // eventual logic: if non-Cartesian, use explicit
 // if Cartesian, if non-variable, use the constant coefficient super-fast code
 // otherwise, use the variable coefficient code 

}
 
void Microenvironment::display_information( std::ostream& os )
{
	os << std::endl << "Microenvironment summary: " << name << ": " << std::endl; 
	mesh.display_information( os ); 
	os << "Densities: (" << number_of_densities() << " total)" << std::endl; 
	for( unsigned int i = 0 ; i < density_names.size() ; i++ )
	{
		os << "   " << density_names[i] << ":" << std::endl
		<< "     units: " << density_units[i] << std::endl 
		<< "     diffusion coefficient: " << diffusion_coefficients[i]  
			<< " " << spatial_units << "^2 / " << time_units << std::endl
		<< "     decay rate: " << decay_rates[i] 
			<< " " << time_units << "^-1" << std::endl 
		<< "     diffusion length scale: " << sqrt( diffusion_coefficients[i] / ( 1e-12 + decay_rates[i] ) ) 
			<< " " << spatial_units << std::endl 
		<< "     initial condition: " << default_microenvironment_options.initial_condition_vector[i] 
			<< " " << density_units[i] << std::endl 
		<< "     boundary condition: " << default_microenvironment_options.Dirichlet_condition_vector[i] 
			<< " " << density_units[i] << " (enabled: "; 
		if( dirichlet_activation_vector[i] == true )
		{ os << "true"; }
		else
		{ os << "false"; }
		os << ")" << std::endl; 
	}
	os << std::endl; 
	
	return; 
}
	
unsigned int Microenvironment::number_of_voxel_faces( void )
{ return mesh.voxel_faces.size(); } 

void Microenvironment::write_to_matlab( std::string filename )
{
	sync_aos_from_soa_if_dirty(); // flush diffusion results to AoS before reading it for output
	int number_of_data_entries = mesh.voxels.size();
	int size_of_each_datum = 3 + 1 + (*p_density_vectors)[0].size();

	FILE* fp = write_matlab_header( size_of_each_datum, number_of_data_entries,  filename, "multiscale_microenvironment" );  

	// storing data as cols 
	for( int i=0; i < number_of_data_entries ; i++ )
	{
		fwrite( (char*) &( mesh.voxels[i].center[0] ) , sizeof(double) , 1 , fp ); 
		fwrite( (char*) &( mesh.voxels[i].center[1] ) , sizeof(double) , 1 , fp );   
		fwrite( (char*) &( mesh.voxels[i].center[2] ) , sizeof(double) , 1 , fp ); 
		fwrite( (char*) &( mesh.voxels[i].volume ) , sizeof(double) , 1 , fp ); 

		// densities  

		for( unsigned int j=0 ; j < (*p_density_vectors)[i].size() ; j++)
		{ fwrite( (char*) &( ((*p_density_vectors)[i])[j] ) , sizeof(double) , 1 , fp ); }
	}

	fclose( fp ); 
	return;
}



void Microenvironment::simulate_bulk_sources_and_sinks( double dt )
{
	if( !bulk_source_sink_solver_setup_done )
	{
		bulk_source_sink_solver_temp1.resize( mesh.voxels.size() , zero );
		bulk_source_sink_solver_temp2.resize( mesh.voxels.size() , zero );
		bulk_source_sink_solver_temp3.resize( mesh.voxels.size() , zero );
		
		bulk_source_sink_solver_setup_done = true; 
	}
	
	#pragma omp parallel for
	for( unsigned int i=0; i < mesh.voxels.size() ; i++ )
	{
		bulk_supply_rate_function( this,i, &bulk_source_sink_solver_temp1[i] ); // temp1 = S
		bulk_supply_target_densities_function( this,i, &bulk_source_sink_solver_temp2[i]); // temp2 = T
		bulk_uptake_rate_function( this,i, &bulk_source_sink_solver_temp3[i] ); // temp3 = U

		
		bulk_source_sink_solver_temp2[i] *= bulk_source_sink_solver_temp1[i]; // temp2 = S*T
		axpy( &(*p_density_vectors)[i] , dt , bulk_source_sink_solver_temp2[i] ); // out = out + dt*temp2 = out + dt*S*T
		bulk_source_sink_solver_temp3[i] += bulk_source_sink_solver_temp1[i]; // temp3 = U+S
		bulk_source_sink_solver_temp3[i] *= dt; // temp3 = dt*(U+S)
		bulk_source_sink_solver_temp3[i] += one; // temp3 = 1 + dt*(U+S)
		
		(*p_density_vectors)[i] /= bulk_source_sink_solver_temp3[i];
	}
	
	return; 
}

void Microenvironment::simulate_cell_sources_and_sinks( std::vector<Basic_Agent*>& basic_agent_list , double dt )
{
	#pragma omp parallel for
	for( unsigned int i=0 ; i < basic_agent_list.size() ; i++ )
	{		
		basic_agent_list[i]->simulate_secretion_and_uptake( this , dt ); 
	}
	
	return; 
}

void Microenvironment::simulate_cell_sources_and_sinks( double dt )
{
	simulate_cell_sources_and_sinks(all_basic_agents, dt);
}

void Microenvironment::simulate_diffusion_and_secretion_gpu( double dt )
{
	// This combined step is only valid with the GPU LOD solver selected.
	if( diffusion_decay_solver != diffusion_decay_solver__constant_coefficients_LOD_3D_GPU )
	{
		// Not in GPU mode: fall back to the standard two-call sequence so the method
		// is always safe to call.
		simulate_diffusion_decay( dt );
		simulate_cell_sources_and_sinks( dt );
		return;
	}

	// First call also performs solver setup (and a fused first diffusion step) on the
	// CPU; do that the normal way, then the cell step, so coefficients exist before we
	// build the device field. Subsequent calls take the resident fast path below.
	if( !diffusion_solver_setup_done )
	{
		simulate_diffusion_decay( dt );          // CPU setup + first solve, leaves soa_p current
		simulate_cell_sources_and_sinks( dt );
		return;
	}

	gpu_field* g = gpu_ensure_field( *this );

	// Detect whether any Dirichlet nodes exist (no precomputed index list in BioFVM).
	// Cheap O(nv) scan with early-out; negligible vs. the diffusion solve. When present,
	// we route the field through the host to re-impose them (see below).
	bool has_dirichlet = false;
	{
		const unsigned int nvox = mesh.voxels.size();
		for( unsigned int i = 0; i < nvox; i++ )
			if( mesh.voxels[i].is_Dirichlet ) { has_dirichlet = true; break; }
	}

	// ---- get the field onto the device, uploading only when necessary ----
	// If we are already resident (device authoritative, soa_p stale) AND there are no
	// external host writes pending AND no Dirichlet nodes to re-impose on the host, the
	// device field is already current from the previous step: skip the upload entirely.
	// This is what makes the steady-state per-step field transfer ZERO.
	const bool host_wrote = aos_dirty;          // external AoS write (dose/init) pending
	if( host_wrote )
		sync_soa_from_aos_if_dirty();           // pack AoS -> soa_p

	if( !gpu_resident || host_wrote || has_dirichlet )
	{
		// Need the current field in soa_p, then upload. When resident, first pull the
		// device's authoritative copy down (so dirichlet/host edits compose correctly).
		sync_soa_from_gpu_if_resident();        // device -> soa_p (clears gpu_resident)
		if( has_dirichlet )
			apply_dirichlet_conditions();        // writes both AoS and soa_p
		gpu_upload( g, get_soa_p() );
	}
	// else: device already holds the up-to-date field; nothing to upload.

	gpu_solve_3D_LOD( g );

	// ---- pack per-cell secretion batch from all active cells (small transfer) ----
	// Reuse a persistent batch buffer across steps to avoid per-step (re)allocation of
	// the n*ns coefficient arrays (these dominated the fallback step time otherwise).
	const unsigned int ns = number_of_densities();
	const unsigned int n  = (unsigned int)all_basic_agents.size();
	static gpu_secretion_batch batch; // persistent across steps (serial stepping)
	batch.n_cells = n;
	if( batch.voxel.size() != n )        batch.voxel.resize( n );
	if( batch.temp1.size() != (size_t)n*ns )
	{
		batch.temp1.resize( (size_t)n*ns );
		batch.temp2.resize( (size_t)n*ns );
		batch.temp_export2.resize( (size_t)n*ns );
	}
	#pragma omp parallel for
	for( unsigned int c = 0; c < n; c++ )
	{
		all_basic_agents[c]->pack_secretion_row( dt, batch.voxel[c],
			&batch.temp1[(size_t)c*ns], &batch.temp2[(size_t)c*ns],
			&batch.temp_export2[(size_t)c*ns] );
	}
	gpu_apply_secretion( g, batch );

	// ---- leave the field resident on the device; do NOT download ----
	// The authoritative field now lives on the device. soa_p is stale. The next genuine
	// host read (sensing / I/O via unpack_from_soa) will trigger exactly one download
	// through sync_soa_from_gpu_if_resident(). Between consecutive GPU steps there is no
	// host read, so no field transfer occurs.
	gpu_resident = true;
	soa_is_authoritative = true;
	// soa_dirty stays false: the up-to-date data is on the device, not in soa_p. The
	// download path (gpu_resident) is what refreshes AoS, via unpack_from_soa.

	if( has_dirichlet )
	{
		// Re-impose Dirichlet on the device-backed field by routing through the host:
		// pull down, apply, push back. Only when Dirichlet nodes exist.
		sync_soa_from_gpu_if_resident();
		apply_dirichlet_conditions();
		gpu_upload( g, get_soa_p() );
		gpu_resident = true;
	}
	return;
}

void Microenvironment::update_rates( void )
{
	if( supply_target_densities_times_supply_rates.size() != number_of_voxels() )
	{ supply_target_densities_times_supply_rates.assign( number_of_voxels() , zero ); }

	if( supply_rates.size() != number_of_voxels() )
	{ supply_rates.assign( number_of_voxels() , zero ); }
	
	if( uptake_rates.size() != number_of_voxels() )
	{ uptake_rates.assign( number_of_voxels() , zero ); }

	#pragma omp parallel for 
	for( unsigned int i=0 ; i < number_of_voxels() ; i++ )
	{
		bulk_uptake_rate_function( this,i, &(uptake_rates[i]) ); 		
		bulk_supply_rate_function( this,i, &(supply_rates[i]) ); 		
		bulk_supply_target_densities_function( this,i, &(supply_target_densities_times_supply_rates[i]) );
		
		supply_target_densities_times_supply_rates[i] *= supply_rates[i]; 
	}
	return; 
}

std::vector<gradient>& Microenvironment::gradient_vector(int i, int j, int k)
{
	int n = voxel_index(i,j,k);
	if( gradient_lazy_active )
	{ ensure_gradient_filled( n ); }
	else if( gradient_vector_computed[n] == false )
	{
		compute_gradient_vector( n );
	}
	
	return gradient_vectors[n];
}

std::vector<gradient>& Microenvironment::gradient_vector(int i, int j )
{
	int n = voxel_index(i,j,0);
	if( gradient_lazy_active )
	{ ensure_gradient_filled( n ); }
	else if( gradient_vector_computed[n] == false )
	{
		compute_gradient_vector( n );
	}
	
	return gradient_vectors[n];
}

std::vector<gradient>& Microenvironment::gradient_vector(int n )
{
	// if the gradient has not yet been computed, then do it!
	if( gradient_lazy_active )
	{ ensure_gradient_filled( n ); }
	else if( gradient_vector_computed[n] == false )
	{
		compute_gradient_vector( n );
	}
	
	
	return gradient_vectors[n];
}
	
std::vector<gradient>& Microenvironment::nearest_gradient_vector( std::vector<double>& position )
{
	int n = nearest_voxel_index( position );
	if( gradient_lazy_active )
	{ ensure_gradient_filled( n ); }
	else if( gradient_vector_computed[n] == false )
	{
		compute_gradient_vector( n );
	}
	
	return gradient_vectors[n];
}

void Microenvironment::compute_all_gradient_vectors( void )
{
	// Flush pending AoS writes (a cell sensed the field this step) so the snapshot is
	// the authoritative field, as the reference reads the live AoS.
	sync_soa_from_aos_if_dirty();

	const unsigned int nv_g = mesh.voxels.size();
	const size_t n_field = (size_t)number_of_densities() * nv_g;
	gradient_snapshot.assign( soa_p, soa_p + n_field );
	if( gradient_stamp.size != nv_g ) { gradient_stamp.resize( nv_g ); }
	gradient_epoch++;
	gradient_lazy_active = true;
	gradient_vector_computed.assign( nv_g, true );
}

void Microenvironment::ensure_gradient_filled( unsigned int n )
{
	const unsigned int done = 2*gradient_epoch;
	const unsigned int busy = done - 1;
	std::atomic<unsigned int>& stamp = gradient_stamp.p[n];
	unsigned int seen = stamp.load( std::memory_order_acquire );
	while( seen != done )
	{
		if( seen != busy && stamp.compare_exchange_weak( seen, busy, std::memory_order_acquire ) )
		{
			fill_gradient_from_snapshot( n );
			stamp.store( done, std::memory_order_release );
			return;
		}
		seen = stamp.load( std::memory_order_acquire );
	}
}

// One voxel of the centred-difference gradient (one-sided at the domain edges), from
// gradient_snapshot. Same formulas and operation order as the former eager loop.
void Microenvironment::fill_gradient_from_snapshot( unsigned int n )
{
	const unsigned int nq = number_of_densities();
	const unsigned int nv_g = mesh.voxels.size();
	const unsigned int nxg = mesh.x_coordinates.size();
	const unsigned int nyg = mesh.y_coordinates.size();
	const unsigned int nzg = mesh.z_coordinates.size();
	const bool has_z = nzg > 1;
	const unsigned int i = n % nxg;
	const unsigned int j = ( n / nxg ) % nyg;
	const unsigned int k = n / ( nxg * nyg );
	// Voxel strides from the mesh, not thomas_*_jump: only the LOD solvers set those, so with
	// another solver (cn_adi, spectral) they stayed 0 and every gradient was 0 (no chemotaxis).
	const int ij = 1, jj = (int) nxg, kj = (int)( nxg * nyg );

	int xm = -ij, xp = ij; double xs = 1.0 / ( 2.0 * mesh.dx );
	if( i == 0 )          { xm = 0;  xs = 1.0 / mesh.dx; }
	else if( i == nxg-1 ) { xp = 0;  xs = 1.0 / mesh.dx; }
	int ym = -jj, yp = jj; double ys = 1.0 / ( 2.0 * mesh.dy );
	if( j == 0 )          { ym = 0;  ys = 1.0 / mesh.dy; }
	else if( j == nyg-1 ) { yp = 0;  ys = 1.0 / mesh.dy; }
	int zm = -kj, zp = kj; double zs = 1.0 / ( 2.0 * mesh.dz );
	if( k == 0 )          { zm = 0;  zs = 1.0 / mesh.dz; }
	else if( k == nzg-1 ) { zp = 0;  zs = 1.0 / mesh.dz; }

	std::vector<gradient>& gv = gradient_vectors[n];
	for( unsigned int q=0; q < nq ; q++ )
	{
		const double* f = gradient_snapshot.data() + (size_t)q*nv_g + n;
		double* g = gv[q].data();
		g[0] = ( f[xp] - f[xm] ) * xs;
		g[1] = ( f[yp] - f[ym] ) * ys;
		if( has_z ) { g[2] = ( f[zp] - f[zm] ) * zs; }
	}
}

void Microenvironment::compute_gradient_vector( int n )
{
	static double inv_two_dx = 0.0;
	static double inv_two_dy = 0.0;
	static double inv_two_dz = 0.0;
	static bool gradient_constants_defined = false;
	std::vector<unsigned int> indices(3,0);

	if( gradient_constants_defined == false )
	{
		inv_two_dx = 1.0 / ( 2.0 * mesh.dx );
		inv_two_dy = 1.0 / ( 2.0 * mesh.dy );
		inv_two_dz = 1.0 / ( 2.0 * mesh.dz );
		gradient_constants_defined = true;
	}

	// See compute_all_gradient_vectors: ensure SoA is current before reading soa_p,
	// otherwise a mid-step sense (which sets aos_dirty) leaves soa_p stale here.
	sync_soa_from_aos_if_dirty();

	indices = cartesian_indices( n );
	const unsigned int nq = number_of_densities();
	const unsigned int nv_g = mesh.voxels.size();
	const double* __restrict__ sg = soa_p;
	// strides from the mesh (see fill_gradient_from_snapshot)
	const int thomas_i_jump = 1;
	const int thomas_j_jump = (int) mesh.x_coordinates.size();
	const int thomas_k_jump = thomas_j_jump * (int) mesh.y_coordinates.size();

	// d/dx
	if( indices[0] > 0 && indices[0] < mesh.x_coordinates.size()-1 )
	{
		for( unsigned int q=0; q < nq ; q++ )
			gradient_vectors[n][q][0] = ( sg[q*nv_g + n+thomas_i_jump] - sg[q*nv_g + n-thomas_i_jump] ) * inv_two_dx;
		gradient_vector_computed[n] = true;
	}

	if( mesh.y_coordinates.size() == 1 )
	{ return; }

	// d/dy
	if( indices[1] > 0 && indices[1] < mesh.y_coordinates.size()-1 )
	{
		for( unsigned int q=0; q < nq ; q++ )
			gradient_vectors[n][q][1] = ( sg[q*nv_g + n+thomas_j_jump] - sg[q*nv_g + n-thomas_j_jump] ) * inv_two_dy;
		gradient_vector_computed[n] = true;
	}

	if( mesh.z_coordinates.size() == 1 )
	{ return; }

	// d/dz
	if( indices[2] > 0 && indices[2] < mesh.z_coordinates.size()-1 )
	{
		for( unsigned int q=0; q < nq ; q++ )
			gradient_vectors[n][q][2] = ( sg[q*nv_g + n+thomas_k_jump] - sg[q*nv_g + n-thomas_k_jump] ) * inv_two_dz;
		gradient_vector_computed[n] = true;
	}

	return;
}

void Microenvironment::reset_all_gradient_vectors( void )
{
	for( unsigned int k=0 ; k < mesh.voxels.size() ; k++ )
	{
		for( unsigned int i=0 ; i < number_of_densities() ; i++ )
		{
			(gradient_vectors[k])[i].resize( 3, 0.0 );
		}
	}
	gradient_vector_computed.assign( mesh.voxels.size() , false ); 	
	gradient_lazy_active = false;
}


Microenvironment microenvironment; 

Microenvironment_Options::Microenvironment_Options()
{
	use_oxygen_as_first_field = true; 
	
	if( get_default_microenvironment() != NULL )
	{
		pMicroenvironment = get_default_microenvironment(); 
	}
	else
	{
		pMicroenvironment = &microenvironment; 
		set_default_microenvironment( pMicroenvironment ); 
	}
	name = "microenvironment"; 
	
	time_units = "min"; 
	spatial_units = "micron"; 
	dx = 20; 
	dy = 20; 
	dz = 20; 
	
	outer_Dirichlet_conditions = false; 
	Dirichlet_condition_vector.assign( pMicroenvironment->number_of_densities() , 1.0 ); 
	Dirichlet_activation_vector.assign( pMicroenvironment->number_of_densities() , false ); 
	
	initial_condition_vector.resize(0); //  = Dirichlet_condition_vector; 
	
	// set a far-field value for oxygen (assumed to be in the first field)
	Dirichlet_condition_vector[0] = 38.0; 
	
	simulate_2D = false; 
	
	X_range.resize(2,500.0); 
	X_range[0] *= -1.0;
	
	Y_range.resize(2,500.0); 
	Y_range[0] *= -1.0;
	
	Z_range.resize(2,500.0); 
	Z_range[0] *= -1.0;
	
	calculate_gradients = false; 
	
	track_internalized_substrates_in_each_agent = false; 

	Dirichlet_all.push_back( true ); 
//	Dirichlet_interior.push_back( true ); 
	Dirichlet_xmin.push_back( false ); 
	Dirichlet_xmax.push_back( false ); 
	Dirichlet_ymin.push_back( false ); 
	Dirichlet_ymax.push_back( false ); 
	Dirichlet_zmin.push_back( false ); 
	Dirichlet_zmax.push_back( false ); 

	default_microenvironment_options.Dirichlet_xmin_values.push_back( 1.0 ); 
	default_microenvironment_options.Dirichlet_xmax_values.push_back( 1.0 ); 
	default_microenvironment_options.Dirichlet_ymin_values.push_back( 1.0 ); 
	default_microenvironment_options.Dirichlet_ymax_values.push_back( 1.0 ); 
	default_microenvironment_options.Dirichlet_zmin_values.push_back( 1.0 ); 
	default_microenvironment_options.Dirichlet_zmax_values.push_back( 1.0 ); 
	
	return; 
}

Microenvironment_Options default_microenvironment_options; 

void initialize_microenvironment( void )
{
	// create and name a microenvironment; 
	microenvironment.name = default_microenvironment_options.name;
	// register the diffusion solver 
	if( default_microenvironment_options.simulate_2D == true )
	{
		microenvironment.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_2D; 
		// opt-in exact spectral step: BIOFVM_SOLVER=spectral (default stays LOD)
		if( spectral_solver_requested() )
		{ microenvironment.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_spectral_2D; }
		// opt-in second-order ADI step: BIOFVM_SOLVER=cn_adi
		if( cn_adi_solver_requested() )
		{ microenvironment.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_CN_ADI_2D; }
	}
	else
	{
		microenvironment.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_3D; 
	}
	
	// set the default substrate to oxygen (with typical units of mmHg)
	if( default_microenvironment_options.use_oxygen_as_first_field == true )
	{
		microenvironment.set_density(0, "oxygen" , "mmHg" );
		microenvironment.diffusion_coefficients[0] = 1e5; 
		microenvironment.decay_rates[0] = 0.1; 
	}
	
	// resize the microenvironment  
	if( default_microenvironment_options.simulate_2D == true )
	{
		default_microenvironment_options.Z_range[0] = -default_microenvironment_options.dz/2.0; 
		default_microenvironment_options.Z_range[1] = default_microenvironment_options.dz/2.0;
	}
	microenvironment.resize_space( default_microenvironment_options.X_range[0], default_microenvironment_options.X_range[1] ,
		default_microenvironment_options.Y_range[0], default_microenvironment_options.Y_range[1],
		default_microenvironment_options.Z_range[0], default_microenvironment_options.Z_range[1],
		default_microenvironment_options.dx,default_microenvironment_options.dy,default_microenvironment_options.dz );

	// Size-based GPU solver selection (3D only). The GPU-resident LOD solver only wins
	// on large grids; on small grids the CPU SoA solver is faster (kernel-launch +
	// transpose overhead dominates). Benchmarks (RTX 4090): GPU loses to CPU-opt at
	// 256K voxels, wins ~1.7x at 4M. So we switch to the GPU solver only when (a) this
	// build actually has a CUDA backend and (b) the grid is at/above a voxel threshold.
	// In a CPU-only build gpu_backend_is_cuda() is false, so this never triggers.
	// Threshold default 1,000,000 voxels; override with BIOFVM_GPU_MIN_VOXELS.
	if( default_microenvironment_options.simulate_2D == false && gpu_backend_is_cuda() )
	{
		unsigned long long min_voxels = 1000000ULL;
		if( const char* env = std::getenv( "BIOFVM_GPU_MIN_VOXELS" ) )
		{
			unsigned long long v = std::strtoull( env, nullptr, 10 );
			if( v > 0 ) min_voxels = v;
		}
		if( (unsigned long long)microenvironment.number_of_voxels() >= min_voxels )
		{
			microenvironment.diffusion_decay_solver = diffusion_decay_solver__constant_coefficients_LOD_3D_GPU;
			std::cout << "BioFVM: grid has " << microenvironment.number_of_voxels()
				<< " voxels (>= " << min_voxels << "); using GPU-resident LOD 3D solver." << std::endl;
		}
	}

	// set units
	microenvironment.spatial_units = default_microenvironment_options.spatial_units;
	microenvironment.time_units = default_microenvironment_options.time_units;
	microenvironment.mesh.units = default_microenvironment_options.spatial_units;

	// set the initial densities to the values set in the initial_condition_vector
	
	// if the initial condition vector has not been set, use the Dirichlet condition vector 
	if( default_microenvironment_options.initial_condition_vector.size() != 
		microenvironment.number_of_densities() )
	{
		std::cout << "BioFVM Warning: Initial conditions not set. " << std::endl 
				  << "                Using Dirichlet condition vector to set initial substrate values!" << std::endl 
				  << "                In the future, set default_microenvironment_options.initial_condition_vector." 
				  << std::endl << std::endl;  
		default_microenvironment_options.initial_condition_vector = default_microenvironment_options.Dirichlet_condition_vector; 
	}

	// set the initial condition
	set_microenvironment_initial_condition();
}

void set_microenvironment_initial_condition( void )
{
	if (default_microenvironment_options.initial_condition_from_file_enabled)
	{
		if (default_microenvironment_options.initial_condition_file_type=="matlab")
		{
			load_initial_conditions_from_matlab(default_microenvironment_options.initial_condition_file);
		}
		else if (default_microenvironment_options.initial_condition_file_type=="csv" || default_microenvironment_options.initial_condition_file_type=="CSV")
		{
			load_initial_conditions_from_csv(default_microenvironment_options.initial_condition_file);
		}
		else // eventually can add other file types
		{
			std::cout << "ERROR : Load BioFVM initial conditions from " << default_microenvironment_options.initial_condition_file_type << " not yet supported." << std::endl;
			exit(-1);
		}
	}
	else // do what was done before
	{
		for (unsigned int n = 0; n < microenvironment.number_of_voxels(); n++)
		{ microenvironment.density_vector(n) = default_microenvironment_options.initial_condition_vector; }
	}

	// now, figure out which sides have BCs (for at least one substrate): 

	bool xmin = false; 
	bool xmax = false; 
	bool ymin = false; 
	bool ymax = false; 
	bool zmin = false; 
	bool zmax = false; 
	
	if( default_microenvironment_options.outer_Dirichlet_conditions == true )
	{
		for( int n=0 ; n < microenvironment.number_of_densities() ; n++ )
		{
			if( default_microenvironment_options.Dirichlet_all[n] || 
				default_microenvironment_options.Dirichlet_xmin[n] )
				{ xmin = true; }
			
			if( default_microenvironment_options.Dirichlet_all[n] || 
				default_microenvironment_options.Dirichlet_xmax[n] )
				{ xmax = true; }
			
			if( default_microenvironment_options.Dirichlet_all[n] || 
				default_microenvironment_options.Dirichlet_ymin[n] )
				{ ymin = true; }
			
			if( default_microenvironment_options.Dirichlet_all[n] || 
				default_microenvironment_options.Dirichlet_ymax[n] )
				{ ymax = true; }
				
			if( default_microenvironment_options.Dirichlet_all[n] || 
				default_microenvironment_options.Dirichlet_zmin[n] )
				{ zmin = true; }
			
			if( default_microenvironment_options.Dirichlet_all[n] || 
				default_microenvironment_options.Dirichlet_zmax[n] )
				{ zmax = true; }
		}
		
		// add the Dirichlet nodes in the right places 
		
	}
	std::cout << "which boundaries?" << std::endl; 
	std::cout << xmin << " " << xmax << " " << ymin << " " << ymax << " " << zmin << " " << zmax << std::endl; 

	// add the Dirichlet nodes in the right places 
	// now, go in and set the values 
	if( default_microenvironment_options.outer_Dirichlet_conditions == true ) 
	{
		// set xmin if xmin = true or all = true 
		if( xmin == true )
		{
			for( unsigned int k=0 ; k < microenvironment.mesh.z_coordinates.size() ; k++ )
			{
				int I = 0; 
				// set Dirichlet conditions along the xmin outer edges 
				for( unsigned int j=0 ; j < microenvironment.mesh.y_coordinates.size() ; j++ )
				{
					// set the value 
					microenvironment.add_dirichlet_node( microenvironment.voxel_index(I,j,k) , default_microenvironment_options.Dirichlet_xmin_values );
					
					// set the activation 
					microenvironment.set_substrate_dirichlet_activation( microenvironment.voxel_index(I,j,k) , 
					default_microenvironment_options.Dirichlet_xmin ); 
					
				}
			}
		}			
		
		// set xmax if xmax = true or all = true 
		if( xmax == true )
		{
			for( unsigned int k=0 ; k < microenvironment.mesh.z_coordinates.size() ; k++ )
			{
				int I = microenvironment.mesh.x_coordinates.size()-1;; 
				// set Dirichlet conditions along the xmax outer edges 
				for( unsigned int j=0 ; j < microenvironment.mesh.y_coordinates.size() ; j++ )
				{
					// set the values 
					microenvironment.add_dirichlet_node( microenvironment.voxel_index(I,j,k) , default_microenvironment_options.Dirichlet_xmax_values );
					
					// set the activation 
					microenvironment.set_substrate_dirichlet_activation( microenvironment.voxel_index(I,j,k) , 
					default_microenvironment_options.Dirichlet_xmax ); 
				}
			}
		}			
		
		// set ymin if ymin = true or all = true 
		if( ymin == true )
		{
			for( unsigned int k=0 ; k < microenvironment.mesh.z_coordinates.size() ; k++ )
			{
				int J = 0; // microenvironment.mesh.x_coordinates.size()-1;; 
				// set Dirichlet conditions along the ymin outer edges 
				for( unsigned int i=0 ; i < microenvironment.mesh.x_coordinates.size() ; i++ )
				{
					// set the values 
					microenvironment.add_dirichlet_node( microenvironment.voxel_index(i,J,k) , default_microenvironment_options.Dirichlet_ymin_values );
					
					// set the activation 
					microenvironment.set_substrate_dirichlet_activation( microenvironment.voxel_index(i,J,k) , 
					default_microenvironment_options.Dirichlet_ymin ); 
				}
			}
		}	
		
		// set ymzx if ymax = true or all = true; 
		if( ymax == true )
		{
			for( unsigned int k=0 ; k < microenvironment.mesh.z_coordinates.size() ; k++ )
			{
				int J = microenvironment.mesh.y_coordinates.size()-1;; 
				// set Dirichlet conditions along the ymin outer edges 
				for( unsigned int i=0 ; i < microenvironment.mesh.x_coordinates.size() ; i++ )
				{
					// set the value 
					microenvironment.add_dirichlet_node( microenvironment.voxel_index(i,J,k) , default_microenvironment_options.Dirichlet_ymax_values );
					
					// set the activation 
					microenvironment.set_substrate_dirichlet_activation( microenvironment.voxel_index(i,J,k) , 
					default_microenvironment_options.Dirichlet_ymax ); 
				}
			}
		}	
		
		// if not 2D:
		if( default_microenvironment_options.simulate_2D == false )
		{
			// set zmin if zmin = true or all = true 
			if( zmin == true )
			{
				for( unsigned int j=0 ; j < microenvironment.mesh.y_coordinates.size() ; j++ )
				{
					int K = 0; // microenvironment.mesh.z_coordinates.size()-1;; 
					// set Dirichlet conditions along the ymin outer edges 
					for( unsigned int i=0 ; i < microenvironment.mesh.x_coordinates.size() ; i++ )
					{
						// set the value 
						microenvironment.add_dirichlet_node( microenvironment.voxel_index(i,j,K) , default_microenvironment_options.Dirichlet_zmin_values );
					
						// set the activation 
						microenvironment.set_substrate_dirichlet_activation( microenvironment.voxel_index(i,j,K) , 
						default_microenvironment_options.Dirichlet_zmin ); 
					}
				}
			}				
			
			// set zmax if zmax = true or all = true 
			if( zmax == true )
			{
				for( unsigned int j=0 ; j < microenvironment.mesh.y_coordinates.size() ; j++ )
				{
					int K = microenvironment.mesh.z_coordinates.size()-1;; 
					// set Dirichlet conditions along the ymin outer edges 
					for( unsigned int i=0 ; i < microenvironment.mesh.x_coordinates.size() ; i++ )
					{
						// set the value 
						microenvironment.add_dirichlet_node( microenvironment.voxel_index(i,j,K) , default_microenvironment_options.Dirichlet_zmax_values );
						
						// set the activation 
						microenvironment.set_substrate_dirichlet_activation( microenvironment.voxel_index(i,j,K) , 
						default_microenvironment_options.Dirichlet_zmax ); 						
					}
				}
			}				
		}
		
	}

	microenvironment.display_information(std::cout);
	return;
}

void load_initial_conditions_from_matlab(std::string filename)
{
	// The .mat file needs to contain exactly one matrix where each row corresponds to a single voxel.
	// Each row is a vector of values as follows: [x coord, y coord, z coord, substrate id 0 value, substrate id 1 value, ...]
	// Thus, your matrix should be of size #voxels x (3 + #densities) (rows x columns)
	// M will be read in such that each element of M is one of these rows
	std::vector< std::vector<double> > M = read_matlab( filename );
	int num_mat_voxels = M.size();
	int num_mat_features = M[1].size();
	if (num_mat_voxels != microenvironment.number_of_voxels())
	{
		std::cout << "ERROR : Wrong number of voxels supplied in the .mat file specifying BioFVM initial conditions." << std::endl
				  << "\tExpected: " << microenvironment.number_of_voxels() << std::endl
				  << "\tFound: " << num_mat_voxels << std::endl
				  << "\tRemember, save your matrix as a #voxels x (3 + #densities) matrix." << std::endl;
		exit(-1);
	}
	if (num_mat_features != (microenvironment.number_of_densities() + 3))
	{
		std::cout << "ERROR : Wrong number of density values supplied in the .mat file specifying BioFVM initial conditions." << std::endl
				  << "\tExpected: " << microenvironment.number_of_densities() << std::endl
				  << "\tFound: " << num_mat_features - 3 << std::endl
				  << "\tRemember, save your matrix as a #voxels x (3 + #densities) matrix." << std::endl;
		exit(-1);
	}
	std::vector<int> voxel_set = {}; // set to check that no voxel value is set twice
	int voxel_ind;
	std::vector<double> position;
	for (unsigned int i = 0; i < num_mat_voxels; i++)
	{
		position = {M[i][0], M[i][1], M[i][2]};
		voxel_ind = microenvironment.mesh.nearest_voxel_index(position);
		for (unsigned int ci = 0; ci < microenvironment.number_of_densities(); ci++)
		{
			microenvironment.density_vector(voxel_ind)[ci] = M[i][ci+3];
		}
		for (unsigned int j = 0; j < i; j++)
		{
			if (voxel_ind==voxel_set[j])
			{
				std::cout << "ERROR : the matlab-supplied initial conditions for BioFVM repeat the same voxel. Fix the .mat file and try again." << std::endl
						  << "\tPosition that was repeated: " << position << std::endl;
				exit(-1);
			}
		}
		voxel_set.push_back(voxel_ind);
	}

	return;
}

void load_initial_conditions_from_csv(std::string filename)
{
	// The .csv file needs to contain one row per voxel.
	// Each row is a vector of values as follows: [x coord, y coord, z coord, substrate id 0 value, substrate id 1 value, ...]
	// Thus, your table should be of size #voxels x (3 + #densities) (rows x columns)
	// Do not include a header row.

	// open file 
	std::ifstream file( filename, std::ios::in );
	if( !file )
	{ 
		std::cout << "ERROR: " << filename << " not found during cell loading. Quitting." << std::endl; 
		exit(-1);
	}

	// determine if header row exists 
	std::string line; 
	std::getline( file , line );
	char c = line.c_str()[0];
	std::vector<int> substrate_indices;
	bool header_provided = false;
	if( c == 'X' || c == 'x' )
	{ 
		// do not support this with a header yet
		if ((line.c_str()[2] != 'Y' && line.c_str()[2] != 'y') || (line.c_str()[4] != 'Z' && line.c_str()[4] != 'z'))
		{
			std::cout << "ERROR: Header row starts with x but then not y,z? What is this? Exiting now." << std::endl;
			file.close();
			exit(-1);
		}
		std::vector< std::string> column_names; // this will include x,y,z (so make sure to skip those below)
		std::stringstream stream(line);
		std::string field;

		while (std::getline(stream, field, ','))
		{
			column_names.push_back(field);
		}
		for (int i = 3; i<column_names.size(); i++) // skip x,y,z by starting at 3, not 0
		{
			int substrate_index = microenvironment.find_density_index(column_names[i]);
			if (substrate_index == -1)
			{
				std::cout << "ERROR: Substrate " << column_names[i] << " not found in the BioFVM microenvironment. Exiting now." << std::endl;
				file.close();
				exit(-1);
			}
			substrate_indices.push_back(microenvironment.find_density_index(column_names[i]));
		}
		header_provided = true;
	}
	else // no column labels given; just assume that the first n substrates are supplied (n = # columns after x,y,z)
	{
		std::stringstream stream(line);
		std::string field;
		int i = 0;
		while (std::getline(stream, field, ','))
		{
			if (i<3) {continue;} // skip (x,y,z)
			substrate_indices.push_back(i-3); // the substrate index is the column index - 3 (since x,y,z are the first 3 columns)
			i++;
		}
		// in this case, we want to read this first line, so close the file and re-open so that we start with this line
		file.close();
		std::ifstream file(filename, std::ios::in);
		std::getline(file, line);
	}

	std::cout << "Loading substrate initial conditions from CSV file " << filename << " ... " << std::endl;
	std::vector<int> voxel_set = {}; // set to check that no voxel value is set twice
	
	while (std::getline(file, line))
	{
		get_row_from_substrate_initial_condition_csv(voxel_set, line, substrate_indices, header_provided);
	}
	
	if (voxel_set.size() != microenvironment.number_of_voxels())
	{
		std::cout << "ERROR : Wrong number of voxels supplied in the .csv file specifying BioFVM initial conditions." << std::endl
				  << "\tExpected: " << microenvironment.number_of_voxels() << std::endl
				  << "\tFound: " << voxel_set.size() << std::endl
				  << "\tRemember, your table should have dimensions #voxels x (3 + #densities)." << std::endl;
		exit(-1);
	}

	file.close(); 	
	
	return;
}

void get_row_from_substrate_initial_condition_csv(std::vector<int> &voxel_set, const std::string line, const std::vector<int> substrate_indices, const bool header_provided)
{
	static bool warning_issued = false;
	std::vector<double> data;
	csv_to_vector(line.c_str(), data);

	if (!(warning_issued) && !(header_provided) && (data.size() != (microenvironment.number_of_densities() + 3)))
	{
		std::cout << "WARNING: Wrong number of density values supplied in the .csv file specifying BioFVM initial conditions." << std::endl
				  << "\tExpected: " << microenvironment.number_of_voxels() << std::endl
				  << "\tFound: " << data.size() - 3 << std::endl
				  << "\tRemember, save your csv with columns as: x, y, z, substrate_0, substrate_1,...." << std::endl
				  << "\tThis could also be resolved by including a header row \"x,y,z,[substrate_i0,substrate_i1]\"" << std::endl;
		warning_issued = true;
	}

	std::vector<double> position = {data[0], data[1], data[2]};
	int voxel_ind = microenvironment.mesh.nearest_voxel_index(position);
	for (unsigned int ci = 0; ci < substrate_indices.size(); ci++) // column index, counting from the first substrate (or just the index of the vector substrate_indices)
	{
		microenvironment.density_vector(voxel_ind)[substrate_indices[ci]] = data[ci + 3];
	}
	for (unsigned int j = 0; j < voxel_set.size(); j++)
	{
		if (voxel_ind == voxel_set[j])
		{
			std::cout << "ERROR : the csv-supplied initial conditions for BioFVM repeat the same voxel. Fix the .csv file and try again." << std::endl
					  << "\tPosition that was repeated: " << position << std::endl;
			exit(-1);
		}
	}
	voxel_set.push_back(voxel_ind);
}
};
