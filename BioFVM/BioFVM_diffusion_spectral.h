#ifndef __BioFVM_diffusion_spectral_h__
#define __BioFVM_diffusion_spectral_h__

#include "BioFVM_microenvironment.h"

namespace BioFVM {

// Exact DCT/exponential diffusion-decay step (2D, zero-flux). Valid for any dt.
// Falls back to LOD_2D if Dirichlet conditions are active or the mesh is not 2D.
void diffusion_decay_solver__constant_coefficients_spectral_2D( Microenvironment& M, double dt );

// true if environment variable BIOFVM_SOLVER=spectral
bool spectral_solver_requested( void );

}

#endif
