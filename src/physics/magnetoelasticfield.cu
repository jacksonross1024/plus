#include "cudalaunch.hpp"
#include "energy.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "magnetoelasticfield.hpp"
#include "parameter.hpp"
#include "straintensor.hpp"

bool generalMagnetoelastic(const Ferromagnet* magnet) {
  return !(magnet->Bxx_mx.assuredZero() &&
           magnet->Bxx_my.assuredZero() &&
           magnet->Bxx_mz.assuredZero() &&
           magnet->Byy_mx.assuredZero() &&
           magnet->Byy_my.assuredZero() &&
           magnet->Byy_mz.assuredZero() &&
           magnet->Bzz_mx.assuredZero() &&
           magnet->Bzz_my.assuredZero() &&
           magnet->Bzz_mz.assuredZero() &&
           magnet->Bs_xy.assuredZero() &&
           magnet->Bs_xz.assuredZero() &&
           magnet->Bs_yz.assuredZero());
}

CuMagnetoelasticCoefficients magnetoelasticCoefficients(const Ferromagnet* magnet) {
  return CuMagnetoelasticCoefficients{magnet->Bxx_mx.cu(), magnet->Bxx_my.cu(), magnet->Bxx_mz.cu(), magnet->Byy_mx.cu(), magnet->Byy_my.cu(), magnet->Byy_mz.cu(), magnet->Bzz_mx.cu(), magnet->Bzz_my.cu(), magnet->Bzz_mz.cu(), magnet->Bs_xy.cu(), magnet->Bs_xz.cu(), magnet->Bs_yz.cu()};
}

// H_k = -(2/Ms) [ m_k sum_i eps_ii B<ii>_m<k> + sum_{j != k} Bs_kj m_j eps_kj ]
__device__ inline real3 generalMagnetoelasticField(const CuMagnetoelasticCoefficients& c, int idx, real3 m,
                                                   real exx, real eyy, real ezz,
                                                   real exy, real exz, real eyz, real msat) {
  real hx = m.x * (exx * c.xx_mx.valueAt(idx) + eyy * c.yy_mx.valueAt(idx) + ezz * c.zz_mx.valueAt(idx))
          + c.s_xy.valueAt(idx) * m.y * exy + c.s_xz.valueAt(idx) * m.z * exz;
  real hy = m.y * (exx * c.xx_my.valueAt(idx) + eyy * c.yy_my.valueAt(idx) + ezz * c.zz_my.valueAt(idx))
          + c.s_xy.valueAt(idx) * m.x * exy + c.s_yz.valueAt(idx) * m.z * eyz;
  real hz = m.z * (exx * c.xx_mz.valueAt(idx) + eyy * c.yy_mz.valueAt(idx) + ezz * c.zz_mz.valueAt(idx))
          + c.s_xz.valueAt(idx) * m.x * exz + c.s_yz.valueAt(idx) * m.y * eyz;
  const real scale = -2 / msat;
  return real3{scale * hx, scale * hy, scale * hz};
}


bool magnetoelasticAssuredZero(const Ferromagnet* magnet) {
  // use elastodynamics of host if possible
  return (dynamicMagnetoelasticAssuredZero(magnet) &&
          rigidMagnetoelasticAssuredZero(magnet));
}

bool dynamicMagnetoelasticAssuredZero(const Ferromagnet* magnet) {
  // use elastodynamics of host if possible
  bool enableElastodynamics;
  if (magnet->isSublattice()) {
    enableElastodynamics = magnet->hostMagnet()->enableElastodynamics();
  } else {
    enableElastodynamics = magnet->enableElastodynamics();
  }

  return (!enableElastodynamics || magnet->msat.assuredZero() ||
          (magnet->B1.assuredZero() && magnet->B2.assuredZero() && !generalMagnetoelastic(magnet)));
}

bool rigidMagnetoelasticAssuredZero(const Ferromagnet* magnet) {
  // use rigid strain of host if possible
  bool appliedStrain;
  if (magnet->isSublattice()) {
    appliedStrain = (!magnet->hostMagnet()->rigidNormStrain.assuredZero() ||
                     !magnet->hostMagnet()->rigidShearStrain.assuredZero());
  } else {
    appliedStrain = (!magnet->rigidNormStrain.assuredZero() ||
                     !magnet->rigidShearStrain.assuredZero());
  }

  return (!appliedStrain || magnet->msat.assuredZero() ||
          (magnet->B1.assuredZero() && magnet->B2.assuredZero() && !generalMagnetoelastic(magnet)));
}

__global__ void k_dynamicMagnetoelasticField(CuField hField,
                                             const CuField mField,
                                             const CuField strain,
                                             const CuParameter B1,
                                             const CuParameter B2,
                                             const CuParameter msat) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = hField.system;
  const Grid grid = system.grid;
  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (grid.cellInGrid(idx)) {
      hField.setVectorInCell(idx, real3{0, 0, 0});
    }
    return;
  }

  int ip1, ip2;
  for (int i=0; i<3; i++) {
    ip1 = i+1; ip2 = i+2;
    // If they exceed 3, loop around
    if (ip1 >= 3) ip1 -= 3;
    if (ip2 >= 3) ip2 -= 3;

    hField.setValueInCell(idx, i, - 2 / msat.valueAt(idx) *
      (B1.valueAt(idx) *  strain.valueAt(idx, i)       * mField.valueAt(idx, i)   + 
       B2.valueAt(idx) * (strain.valueAt(idx, i+ip1+2) * mField.valueAt(idx, ip1) + 
                          strain.valueAt(idx, i+ip2+2) * mField.valueAt(idx, ip2))));
  }
}

__global__ void k_rigidMagnetoelasticField(CuField hField,
                                           const CuField mField,
                                           const CuVectorParameter normStrain,
                                           const CuVectorParameter shearStrain,
                                           const CuParameter B1,
                                           const CuParameter B2,
                                           const CuParameter msat) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = hField.system;
  const Grid grid = system.grid;
  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (grid.cellInGrid(idx)) {
      hField.setVectorInCell(idx, real3{0, 0, 0});
    }
    return;
  }

  int ip1, ip2;
  for (int i=0; i<3; i++) {
    ip1 = i+1; ip2 = i+2;
    // If they exceed 3, loop around
    if (ip1 >= 3) ip1 -= 3;
    if (ip2 >= 3) ip2 -= 3;

    hField.setValueInCell(idx, i, - 2 / msat.valueAt(idx) *
    (B1.valueAt(idx) *  normStrain.valueAt(idx, i)        * mField.valueAt(idx, i)   + 
     B2.valueAt(idx) * (shearStrain.valueAt(idx, i+ip1-1) * mField.valueAt(idx, ip1) + 
                        shearStrain.valueAt(idx, i+ip2-1) * mField.valueAt(idx, ip2))));
  }
}

__global__ void k_dynamicMagnetoelasticFieldGeneral(CuField hField, const CuField mField, const CuField strain,
                                                    const CuMagnetoelasticCoefficients coef,
                                                    const CuParameter msat) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = hField.system;
  if (!system.inGeometry(idx)) {
    if (system.grid.cellInGrid(idx)) hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }
  hField.setVectorInCell(idx, generalMagnetoelasticField(
      coef, idx, mField.vectorAt(idx),
      strain.valueAt(idx, 0), strain.valueAt(idx, 1), strain.valueAt(idx, 2),
      strain.valueAt(idx, 3), strain.valueAt(idx, 4), strain.valueAt(idx, 5), msat.valueAt(idx)));
}

// Rigid strain: normStrain = (xx, yy, zz), shearStrain = (xy, xz, yz).
__global__ void k_rigidMagnetoelasticFieldGeneral(CuField hField, const CuField mField,
                                                  const CuVectorParameter normStrain,
                                                  const CuVectorParameter shearStrain,
                                                  const CuMagnetoelasticCoefficients coef,
                                                  const CuParameter msat) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = hField.system;
  if (!system.inGeometry(idx)) {
    if (system.grid.cellInGrid(idx)) hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }
  hField.setVectorInCell(idx, generalMagnetoelasticField(
      coef, idx, mField.vectorAt(idx),
      normStrain.valueAt(idx, 0), normStrain.valueAt(idx, 1), normStrain.valueAt(idx, 2),
      shearStrain.valueAt(idx, 0), shearStrain.valueAt(idx, 1), shearStrain.valueAt(idx, 2), msat.valueAt(idx)));
}

Field evalMagnetoelasticField(const Ferromagnet* magnet) {
  Field hField(magnet->system(), 3);
  if (magnetoelasticAssuredZero(magnet)) {
    hField.makeZero();
    return hField;
  }

  int ncells = hField.grid().ncells();
  CuField mField = magnet->magnetization()->field().cu();
  CuParameter B1 = magnet->B1.cu();
  CuParameter B2 = magnet->B2.cu();
  CuParameter msat = magnet->msat.cu();
  const bool general = generalMagnetoelastic(magnet);

  if (!rigidMagnetoelasticAssuredZero(magnet)) {  // maybe use rigid strain
    if (magnet->isSublattice()) {  // use strain from host
      CuVectorParameter normStrain = magnet->hostMagnet()->rigidNormStrain.cu();
      CuVectorParameter shearStrain = magnet->hostMagnet()->rigidShearStrain.cu();

      if (general)
        cudaLaunch(ncells, k_rigidMagnetoelasticFieldGeneral, hField.cu(), mField,
                   normStrain, shearStrain, magnetoelasticCoefficients(magnet), msat);
      else
        cudaLaunch(ncells, k_rigidMagnetoelasticField, hField.cu(), mField,
                  normStrain, shearStrain, B1, B2, msat);
    } else {  // independent magnet
      CuVectorParameter normStrain = magnet->rigidNormStrain.cu();
      CuVectorParameter shearStrain = magnet->rigidShearStrain.cu();

      if (general)
        cudaLaunch(ncells, k_rigidMagnetoelasticFieldGeneral, hField.cu(), mField,
                   normStrain, shearStrain, magnetoelasticCoefficients(magnet), msat);
      else
        cudaLaunch(ncells, k_rigidMagnetoelasticField, hField.cu(), mField,
                  normStrain, shearStrain, B1, B2, msat);
    }

    return hField;
  }

  // otherwise use dynamic strain
  Field strain;
  if (magnet->isSublattice()) {  // use strain from host
    strain = evalStrainTensor(magnet->hostMagnet());
  } else {  // independent magnet
    strain = evalStrainTensor(magnet);
  }

  if (general)
    cudaLaunch(ncells, k_dynamicMagnetoelasticFieldGeneral, hField.cu(), mField,
               strain.cu(), magnetoelasticCoefficients(magnet), msat);
  else
    cudaLaunch(ncells, k_dynamicMagnetoelasticField, hField.cu(), mField,
              strain.cu(), B1, B2, msat);
  return hField;
}


Field evalMagnetoelasticEnergyDensity(const Ferromagnet* magnet) {
  if (magnetoelasticAssuredZero(magnet))
    return Field(magnet->system(), 1, 0.0);
  return evalEnergyDensity(magnet, evalMagnetoelasticField(magnet), 0.5);
}

real evalMagnetoelasticEnergy(const Ferromagnet* magnet) {
  if (magnetoelasticAssuredZero(magnet))
    return 0.0;

  real edens = magnetoelasticEnergyDensityQuantity(magnet).average()[0];
  return energyFromEnergyDensity(magnet, edens);
}

FM_FieldQuantity magnetoelasticFieldQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalMagnetoelasticField, 3,
                          "magnetoelastic_field", "T");
}

FM_FieldQuantity magnetoelasticEnergyDensityQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalMagnetoelasticEnergyDensity, 1,
                          "magnetoelastic_energy_density", "J/m3");
}

FM_ScalarQuantity magnetoelasticEnergyQuantity(const Ferromagnet* magnet) {
  return FM_ScalarQuantity(magnet, evalMagnetoelasticEnergy, "magnetoelastic_energy", "J");
}