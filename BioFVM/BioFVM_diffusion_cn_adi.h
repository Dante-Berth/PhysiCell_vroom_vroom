#ifndef __BioFVM_diffusion_cn_adi_h__
#define __BioFVM_diffusion_cn_adi_h__

#include "BioFVM_microenvironment.h"

namespace BioFVM {

// Peaceman-Rachford ADI (Crank-Nicolson per direction) for 2D regular meshes: second order in time.
// Opt-in with BIOFVM_SOLVER=cn_adi; changes results. See BioFVM_diffusion_cn_adi.cpp.
void diffusion_decay_solver__constant_coefficients_CN_ADI_2D( Microenvironment& M, double dt );

bool cn_adi_solver_requested( void );

}

#endif
