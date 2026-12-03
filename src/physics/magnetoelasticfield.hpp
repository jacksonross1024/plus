#pragma once

#include "parameter.hpp"
#include "quantityevaluator.hpp"

class Ferromagnet;
class Field;


// Assure that the magnetoelastic field and force are 0
bool magnetoelasticAssuredZero(const Ferromagnet*);
bool dynamicMagnetoelasticAssuredZero(const Ferromagnet*);
bool rigidMagnetoelasticAssuredZero(const Ferromagnet*);

// General magnetoelastic coefficients (general-symmetry patch), row i = eps_ii,
// column k = m_k^2, and the three shear couplings.
struct CuMagnetoelasticCoefficients {
  CuParameter xx_mx, xx_my, xx_mz, yy_mx, yy_my, yy_mz, zz_mx, zz_my, zz_mz, s_xy, s_xz, s_yz;
};
bool generalMagnetoelastic(const Ferromagnet* magnet);
CuMagnetoelasticCoefficients magnetoelasticCoefficients(const Ferromagnet* magnet);

Field evalMagnetoelasticField(const Ferromagnet*);
Field evalMagnetoelasticEnergyDensity(const Ferromagnet*);
real evalMagnetoelasticEnergy(const Ferromagnet*);

// Magnetoelastic effective field due to effects of inverse magnetostriction
FM_FieldQuantity magnetoelasticFieldQuantity(const Ferromagnet*);
FM_FieldQuantity magnetoelasticEnergyDensityQuantity(const Ferromagnet*);
FM_ScalarQuantity magnetoelasticEnergyQuantity(const Ferromagnet*);
