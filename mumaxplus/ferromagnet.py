"""Ferromagnet implementation."""

import numpy as _np

from . import _cpp

from .magnet import Magnet
from .dmitensor import DmiTensor
from .fieldquantity import FieldQuantity
from .interparameter import InterParameter
from .parameter import Parameter
from .poissonsystem import PoissonSystem
from .scalarquantity import ScalarQuantity
from .variable import Variable

import warnings
# from .world import World  # imported below to avoid circular imports


def _me_property(name, doc):
    """Property for one general magnetoelastic coefficient (general-symmetry patch)."""

    def getter(self):
        return Parameter(getattr(self._impl, name))

    def setter(self, value):
        getattr(self, name).set(value)

    return property(getter, setter, doc=doc)


class Ferromagnet(Magnet):
    """Create a ferromagnet instance."""
    def __init__(self, world, grid, name="", geometry=None, regions=None):
        """
        Parameters
        ----------
        world : World
            World in which the ferromagnet lives.
        grid : Grid
            The number of cells in x, y, z the ferromagnet should be divided into.
        geometry : None, ndarray, or callable (default=None)
            The geometry of the ferromagnet can be set in three ways.

            1. If the geometry contains all cells in the grid, then use None (the default)
            2. Use an ndarray which specifies for each cell wheter or not it is in the
               geometry.
            3. Use a function which takes x, y, and z coordinates as arguments and returns
               true if this position is inside the geometry and false otherwise.

        regions : None, ndarray, or callable (default=None)
            The regional structure of a ferromagnet can be set in the same three ways
            as the geometry. This parameter indexes each grid cell to a certain region.

            Note
            ----
                The values of `InterParameters` which act between
                different regions are stored in an array with a size that scales with the
                square of the maximal index value. Therefore, if possible, it's good
                practice to keep each region index as close to zero as possible.
                E.g. defining two regions with indices 1 and 500 will work, but occupies more
                memory and will pay in performance than giving them the values 0 and 1.

        name : str (default="")
            The ferromagnet's identifier. If the name is empty (the default), a name for the
            ferromagnet will be created.
        """
        super().__init__(world._impl.add_ferromagnet, world, grid, name, geometry, regions)

    def __repr__(self):
        """Return Ferromagnet string representation."""
        return f"Ferromagnet(grid={self.grid}, name='{self.name}')"

    @property
    def magnetization(self) -> Variable:
        """Direction of the magnetization (normalized)."""
        return Variable(self._impl.magnetization)

    @magnetization.setter
    def magnetization(self, value):
        self.magnetization.set(value)

    @property
    def is_sublattice(self) -> bool:
        """Returns True if the ferromagnet is a sublattice of a host magnet."""
        return self._impl.is_sublattice

    @property
    def enable_demag(self) -> bool:
        """Enable/disable demagnetization switch.
        
        Default = True.
        """
        return self._impl.enable_demag

    @enable_demag.setter
    def enable_demag(self, value):
        self._impl.enable_demag = value

    @property
    def enable_openbc(self) -> bool:
        """Enable/disable open boundary conditions.
        
        When set to False (default), Neumann boundary conditions are applied.
        These affect the calculation of DMI and exchange field terms.
        """
        return self._impl.enable_openbc
    
    @enable_openbc.setter
    def enable_openbc(self, value):
        self._impl.enable_openbc = value

    @property
    def enable_zhang_li_torque(self) -> bool:
        """Enable/disable Zhang-Li spin transfer torque.
        
        Default = True.

        See Also
        --------
        enable_slonczewski_torque
        """
        return self._impl.enable_zhang_li_torque

    @enable_zhang_li_torque.setter
    def enable_zhang_li_torque(self, value):
        self._impl.enable_zhang_li_torque = value

    @property
    def enable_slonczewski_torque(self) -> bool:
        """Enable/disable Slonczewski spin transfer torue.
        
        Default = True.

        See Also
        --------
        enable_zhang_li_torque
        """
        return self._impl.enable_slonczewski_torque

    @enable_slonczewski_torque.setter
    def enable_slonczewski_torque(self, value):
        self._impl.enable_slonczewski_torque = value

    @property
    def enable_combined_spin_transfer_torque(self) -> bool:
        """Enable additive Zhang-Li and Slonczewski spin-transfer torque.

        When True, both torque models may be active at once. Use ``jcur_stt`` for
        Slonczewski and ``jcur_zl`` for Zhang–Li; ``jcur`` is not used. Either
        split current may be left unset (zero) if that torque is not needed.

        Default = False.

        See Also
        --------
        jcur, jcur_stt, jcur_zl, enable_zhang_li_torque, enable_slonczewski_torque
        """
        return self._impl.enable_combined_spin_transfer_torque

    @enable_combined_spin_transfer_torque.setter
    def enable_combined_spin_transfer_torque(self, value):
        self._impl.enable_combined_spin_transfer_torque = value

    @property
    def bias_magnetic_field(self) -> Parameter:
        """Uniform bias magnetic field which will affect a ferromagnet.
        
        The value should be specifed in Teslas.
        """
        return Parameter(self._impl.bias_magnetic_field)

    @bias_magnetic_field.setter
    def bias_magnetic_field(self, value):
        self.bias_magnetic_field.set(value)

    def minimize(self, tol=1e-6, nsamples=10):
        """Minimize the total energy.

        Fast energy minimization, but less robust than :func:`relax`
        when starting from a high energy state.

        Parameters
        ----------
        tol : int / float (default=1e-6)
            The maximum allowed difference between consecutive magnetization
            evaluations when advancing toward an energy minimum.

        nsamples : int (default=10)
            The number of consecutive magnetization evaluations that must not
            differ by more than the tolerance "tol".

        See Also
        --------
        relax
        """
        self._impl.minimize(tol, nsamples)
    
    def relax(self, tol=1e-9):
        """Relax the state to an energy minimum.
        
        The system evolves in time without precession (pure damping) until
        the total energy hits the noise floor.
        Hereafter, relaxation keeps on going until the maximum torque is
        minimized.

        Compared to :func:`minimize`, this function takes a longer time to execute,
        but is more robust when starting from a high energy state (i.e. random).

        Parameters
        ----------
        tol : float, default=1e-9
            The lowest maximum error of the timesolver.

        See Also
        --------
        RelaxTorqueThreshold
        minimize
        """

        if tol >= 1e-5:
            warnings.warn("The set tolerance is greater than or equal to the default value"
                          + " used for the timesolver (1e-5). Using this value results"
                          + " in no torque minimization, only energy minimization.", UserWarning)
        self._impl.relax(tol)

    @property
    def RelaxTorqueThreshold(self) -> float:
        """Threshold torque used for relaxing the system (default = -1).
        
        If set to a negative value (default behaviour),
        the system relaxes until the torque is steady or increasing.
        
        If set to a positive value,
        the system relaxes until the torque is smaller than or equal
        to this threshold.

        See Also
        --------
        relax
        """
        return self._impl.RelaxTorqueThreshold
        
    @RelaxTorqueThreshold.setter
    def RelaxTorqueThreshold(self, value):
        assert value != 0, "The relax threshold should not be zero."
        self._impl.RelaxTorqueThreshold = value

    # ----- MATERIAL PARAMETERS -----------

    @property
    def msat(self) -> Parameter:
        """Saturation magnetization (A/m).
        
        Default = 1.0 A/m
        """
        return Parameter(self._impl.msat)

    @msat.setter
    def msat(self, value):
        self.msat.set(value)

    @property
    def alpha(self) -> Parameter:
        """LLG damping parameter."""
        return Parameter(self._impl.alpha)

    @alpha.setter
    def alpha(self, value):
        self.alpha.set(value)

    @property
    def gamma(self) -> Parameter:
        """Gyromagnetic ratio (rad/Ts).

        Default = 1.7595e11 rad/Ts
        """
        return Parameter(self._impl.gamma)

    @gamma.setter
    def gamma(self, value):
        self.gamma.set(value)

    @property
    def aex(self) -> Parameter:
        """Exchange constant (J/m)."""
        return Parameter(self._impl.aex)

    @aex.setter
    def aex(self, value):
        self.aex.set(value)

    @property
    def inter_exchange(self) -> InterParameter:
        """Exchange constant (J/m) between different regions.
        If set to zero (default), then the harmonic mean of
        the exchange constants of the two regions are used.

        When no exchange interaction between different regions
        is wanted, set `scale_exchange` to zero.

        This parameter should be set with
        
        >>> magnet.inter_exchange.set_between(region1, region2, value)
        >>> magnet.inter_exchange = value # uniform value

        See Also
        --------
        aex, scale_exchange
        """
        return InterParameter(self._impl.inter_exchange)

    @inter_exchange.setter
    def inter_exchange(self, value):
        """Set the interregional exchange value between every
        different region to the same value.
        """
        self.inter_exchange.set(value)

    @property
    def scale_exchange(self) -> InterParameter:
        """Scaling of the exchange constant between different
        regions.

        This parameter can be set with

        >>> magnet.scale_exchange.set_between(region1, region2, value)
        >>> magnet.scale_exchange = value # uniform value

        See Also
        --------
        aex, inter_exchange
        """
        return InterParameter(self._impl.scale_exchange)

    @scale_exchange.setter
    def scale_exchange(self, value):
        """Set the scale factor between every different region
        to the same value.
        """
        self.scale_exchange.set(value)

    @property
    def ku1(self) -> Parameter:
        """Uniaxial anisotropy parameter Ku1 (J/m³).
        
        See Also
        --------
        ku2, anisU
        """
        return Parameter(self._impl.ku1)

    @ku1.setter
    def ku1(self, value):
        self.ku1.set(value)

    @property
    def ku2(self) -> Parameter:
        """Uniaxial anisotropy parameter Ku2 (J/m³).
        
        See Also
        --------
        ku1, anisU
        """
        return Parameter(self._impl.ku2)

    @ku2.setter
    def ku2(self, value):
        self.ku2.set(value)

    @property
    def anisU(self) -> Parameter:
        """Uniaxial anisotropy direction (the easy axis).
        
        See Also
        --------
        ku1, ku2
        """
        return Parameter(self._impl.anisU)

    @anisU.setter
    def anisU(self, value):
        self.anisU.set(value)

    @property
    def ku1_prime(self) -> Parameter:
        """Second uniaxial anisotropy constant Ku1' (J/m³).

        This is a second-order uniaxial anisotropy along a separate easy axis
        defined by `anisU_prime`, independent of the primary uniaxial anisotropy.
        
        See Also
        --------
        anisU_prime, ku1, ku2, anisU
        """
        return Parameter(self._impl.ku1_prime)

    @ku1_prime.setter
    def ku1_prime(self, value):
        self.ku1_prime.set(value)

    @property
    def anisU_prime(self) -> Parameter:
        """Second uniaxial anisotropy direction (easy axis for ku1_prime).
        
        See Also
        --------
        ku1_prime, ku1, ku2, anisU
        """
        return Parameter(self._impl.anisU_prime)

    @anisU_prime.setter
    def anisU_prime(self, value):
        self.anisU_prime.set(value)

    @property
    def kc1(self) -> Parameter:
        """Cubic anisotropy parameter Kc1 (J/m³).
        
        See Also
        --------
        kc2, kc3, anisC1, anisC2
        """
        return Parameter(self._impl.kc1)
    
    @kc1.setter
    def kc1(self, value):
        self.kc1.set(value)

    @property
    def kc2(self) -> Parameter:
        """Cubic anisotropy parameter Kc2 (J/m³).

        See Also
        --------
        kc1, kc3, anisC1, anisC2
        """
        return Parameter(self._impl.kc2)
    
    @kc2.setter
    def kc2(self, value):
        self.kc2.set(value)
        
    @property
    def kc3(self) -> Parameter:
        """Cubic anisotropy parameter Kc3 (J/m³).
        
        See Also
        --------
        kc1, kc2, anisC1, anisC2
        """
        return Parameter(self._impl.kc3)
    
    @kc3.setter
    def kc3(self, value):
        self.kc3.set(value)

    @property
    def anisC1(self) -> Parameter:
        """First cubic anisotropy direction.
        
        See Also
        --------
        kc1, kc2, kc3, anisC2
        """
        return Parameter(self._impl.anisC1)
    
    @anisC1.setter
    def anisC1(self, value):
        self.anisC1.set(value)

    @property
    def anisC2(self) -> Parameter:
        """Second cubic anisotropy direction.
        
        See Also
        --------
        kc1, kc2, kc3, anisC1
        """
        return Parameter(self._impl.anisC2)
    
    @anisC2.setter
    def anisC2(self, value):
        self.anisC2.set(value)

    @property
    def Lambda(self) -> Parameter:
        """Slonczewski Λ parameter.
        
        See Also
        --------
        epsilon_prime, jcur, pol, fixed_layer, fixed_layer_on_top, free_layer_thickness
        """
        return Parameter(self._impl.Lambda)
    
    @Lambda.setter
    def Lambda(self, value):
        self.Lambda.set(value)
    
    @property
    def free_layer_thickness(self) -> Parameter:
        """Slonczewski free layer thickness (m). If set to zero (default),
        then the thickness will be deduced from the mesh size.
        
        See Also
        --------
        epsilon_prime, jcur, Lambda, pol, fixed_layer, fixed_layer_on_top
        """
        return Parameter(self._impl.free_layer_thickness)
    
    @free_layer_thickness.setter
    def free_layer_thickness(self, value):
        self.free_layer_thickness.set(value)
    
    @property
    def fixed_layer_on_top(self) -> bool:
        """The position of the fixed layer. If set to True (default),
        then the layer will be at the top. Otherwise it will be at the bottom.
        
        See Also
        --------
        epsilon_prime, jcur, Lambda, pol, fixed_layer, free_layer_thickness
        """
        return self._impl.fixed_layer_on_top

    @fixed_layer_on_top.setter
    def fixed_layer_on_top(self, value: bool):
        if not type(value) is bool:
            raise TypeError("fixed_layer_on_top should be a boolean")
        self._impl.fixed_layer_on_top = value

    @property
    def epsilon_prime(self) -> Parameter:
        """Slonczewski secondary STT term ε'.
        
        See Also
        --------
        jcur, Lambda, pol, fixed_layer, fixed_layer_on_top, free_layer_thickness
        """
        return Parameter(self._impl.epsilon_prime)
    
    @epsilon_prime.setter
    def epsilon_prime(self, value):
        self.epsilon_prime.set(value)

    @property
    def fixed_layer(self) -> Parameter:
        """Slonczewski fixed layer polarization.
        
        See Also
        --------
        epsilon_prime, jcur, Lambda, pol, fixed_layer_on_top, free_layer_thickness
        """
        return Parameter(self._impl.fixed_layer)
    
    @fixed_layer.setter
    def fixed_layer(self, value):
        self.fixed_layer.set(value)


    @property
    def xi(self) -> Parameter:
        """Non-adiabaticity of the Zhang-Li spin-transfer torque.
        
        See Also
        --------
        jcur, pol, xi_zl
        """
        return Parameter(self._impl.xi)

    @xi.setter
    def xi(self, value):
        self.xi.set(value)

    @property
    def xi_zl(self) -> Parameter:
        """Zhang-Li non-adiabaticity override in combined STT mode.

        When zero (default), ``xi`` is used.

        See Also
        --------
        xi, enable_combined_spin_transfer_torque, jcur_zl, pol_zl
        """
        return Parameter(self._impl.xi_zl)

    @xi_zl.setter
    def xi_zl(self, value):
        self.xi_zl.set(value)

    @property
    def pol(self) -> Parameter:
        """Electrical current polarization.
        
        See Also
        --------
        epsilon_prime, jcur, Lambda, fixed_layer, fixed_layer_on_top, free_layer_thickness, xi, pol_zl
        """
        return Parameter(self._impl.pol)

    @pol.setter
    def pol(self, value):
        self.pol.set(value)

    @property
    def pol_zl(self) -> Parameter:
        """Zhang-Li polarization override in combined STT mode.

        When zero (default), ``pol`` is used.

        See Also
        --------
        pol, enable_combined_spin_transfer_torque, jcur_zl, xi_zl
        """
        return Parameter(self._impl.pol_zl)

    @pol_zl.setter
    def pol_zl(self, value):
        self.pol_zl.set(value)

    @property
    def jcur(self) -> Parameter:
        """Electrical current density (A/m²).

        In combined STT mode, use ``jcur_stt`` and ``jcur_zl`` instead; ``jcur`` is
        ignored and must remain zero.

        See Also
        --------
        jcur_stt, jcur_zl, enable_combined_spin_transfer_torque
        epsilon_prime, Lambda, pol, fixed_layer, fixed_layer_on_top, free_layer_thickness, xi
        """
        return Parameter(self._impl.jcur)

    @jcur.setter
    def jcur(self, value):
        self.jcur.set(value)

    @property
    def jcur_stt(self) -> Parameter:
        """Slonczewski current density (A/m²) in combined STT mode.

        Used for Slonczewski torque when combined STT is enabled. May be zero.

        See Also
        --------
        jcur_zl, jcur, enable_combined_spin_transfer_torque
        """
        return Parameter(self._impl.jcur_stt)

    @jcur_stt.setter
    def jcur_stt(self, value):
        self.jcur_stt.set(value)

    @property
    def jcur_zl(self) -> Parameter:
        """Zhang-Li current density (A/m²) in combined STT mode.

        Used for Zhang–Li torque when combined STT is enabled. May be zero.

        See Also
        --------
        jcur_stt, jcur, enable_combined_spin_transfer_torque
        """
        return Parameter(self._impl.jcur_zl)

    @jcur_zl.setter
    def jcur_zl(self, value):
        self.jcur_zl.set(value)

    @property
    def temperature(self) -> Parameter:
        """Temperature (K).
        
        See Also
        --------
        thermal_noise
        """
        return Parameter(self._impl.temperature)

    @temperature.setter
    def temperature(self, value):
        if self.grid.ncells % 2:
            raise ValueError("The CUDA random number generator used to generate"
                             + " a random noise field only works for an even"
                             + " number of grid cells.\n"
                             + "The used number of grid cells is {}.".format(self.grid.ncells))
        self.temperature.set(value)

    @property
    def dmi_tensor(self) -> DmiTensor:
        """Get the DMI tensor of this Ferromagnet.

        See Also
        --------
        DmiTensor

        Returns
        -------
        DmiTensor
            The DMI tensor of this ferromagnet.
        """
        return DmiTensor(self._impl.dmi_tensor)

    @property
    def applied_potential(self) -> Parameter:
        """The applied electrical potential (V).

        Cells with Nan values do not have an applied potential.

        See Also
        --------
        conductivity, conductivity_tensor
        electrical_potential
        """
        return Parameter(self._impl.applied_potential)

    @applied_potential.setter
    def applied_potential(self, value):
        self.applied_potential.set(value)

    @property
    def conductivity(self) -> Parameter:
        """Conductivity without considering anisotropic magneto resistance (S/m).
        
        See Also
        --------
        conductivity_tensor
        applied_potential, electrical_potential
        """
        return Parameter(self._impl.conductivity)

    @conductivity.setter
    def conductivity(self, value):
        self.conductivity.set(value)

    @property
    def amr_ratio(self) -> Parameter:
        """Anisotropic magneto resistance ratio."""
        return Parameter(self._impl.amr_ratio)

    @amr_ratio.setter
    def amr_ratio(self, value):
        self.amr_ratio.set(value)

    @property
    def frozen_spins(self) -> Parameter:
        """Defines spins that should be fixed by setting torque to (0, 0, 0)
        wherever frozen_spins is not 0."""
        return Parameter(self._impl.frozen_spins)
    
    @frozen_spins.setter
    def frozen_spins(self, value):
        self.frozen_spins.set(value)

    # --- magnetoelasticity ---

    @property
    def B1(self) -> Parameter:
        """First magnetoelastic coupling constant (J/m³).
        
        See Also
        --------
        B2
        """
        return Parameter(self._impl.B1)

    @B1.setter
    def B1(self, value):
        self.B1.set(value)

        warn = False
        if self.B1.is_uniform:
            warn = self.B1.uniform_value > 0
        elif _np.any(self.B1.eval() > 0):
            warn = True
        
        if warn:
            warnings.warn("The first magnetoelastic coupling constant B1"
                          + " is set to a positive value, instead of negative (or zero)."
                          + " Make sure this is intentional!", UserWarning)

    @property
    def B2(self) -> Parameter:
        """Second magnetoelastic coupling constant (J/m³).
        
        See Also
        --------
        B1
        """
        return Parameter(self._impl.B2)

    @B2.setter
    def B2(self, value):
        self.B2.set(value)

        warn = False
        if self.B2.is_uniform:
            warn = self.B2.uniform_value > 0
        elif _np.any(self.B2.eval() > 0):
            warn = True
        
        if warn:
            warnings.warn("The second magnetoelastic coupling constant B2"
                          + " is set to a positive value, instead of negative (or zero)."
                          + " Make sure this is intentional!", UserWarning)

    # --- general magnetoelastic coupling (general-symmetry patch) ---
    # E = sum_i eps_ii sum_k B<ii>_m<k> m_k^2 + 2 sum_{i<j} Bs_<ij> m_i m_j eps_ij  (J/m³),
    # crystal axes along x, y, z. All twelve left at 0 (the default) keeps B1, B2. Any
    # nonzero switches the field, the force and the energy to this form, and B1, B2 are
    # then not used.
    Bxx_mx = _me_property("Bxx_mx", "Coefficient of eps_xx m_x² (J/m³).")
    Bxx_my = _me_property("Bxx_my", "Coefficient of eps_xx m_y² (J/m³).")
    Bxx_mz = _me_property("Bxx_mz", "Coefficient of eps_xx m_z² (J/m³).")
    Byy_mx = _me_property("Byy_mx", "Coefficient of eps_yy m_x² (J/m³).")
    Byy_my = _me_property("Byy_my", "Coefficient of eps_yy m_y² (J/m³).")
    Byy_mz = _me_property("Byy_mz", "Coefficient of eps_yy m_z² (J/m³).")
    Bzz_mx = _me_property("Bzz_mx", "Coefficient of eps_zz m_x² (J/m³).")
    Bzz_my = _me_property("Bzz_my", "Coefficient of eps_zz m_y² (J/m³).")
    Bzz_mz = _me_property("Bzz_mz", "Coefficient of eps_zz m_z² (J/m³).")
    Bs_xy = _me_property("Bs_xy", "Shear coupling: energy 2 Bs_xy m_x m_y eps_xy (J/m³).")
    Bs_xz = _me_property("Bs_xz", "Shear coupling: energy 2 Bs_xz m_x m_z eps_xz (J/m³).")
    Bs_yz = _me_property("Bs_yz", "Shear coupling: energy 2 Bs_yz m_y m_z eps_yz (J/m³).")

    _ME_NORMAL = (("Bxx_mx", "Bxx_my", "Bxx_mz"), ("Byy_mx", "Byy_my", "Byy_mz"), ("Bzz_mx", "Bzz_my", "Bzz_mz"))

    def set_magnetoelastic_general(self, normal, shear):
        """General coupling. ``normal[i][k]`` multiplies eps_ii m_k² (rows xx, yy, zz;
        columns m_x², m_y², m_z²); ``shear`` is (Bs_xy, Bs_xz, Bs_yz). J/m³."""
        for row, names in zip(normal, self._ME_NORMAL):
            for value, name in zip(row, names):
                setattr(self, name, value)
        self.Bs_xy, self.Bs_xz, self.Bs_yz = shear

    def set_magnetoelastic_cubic(self, B1, B2):
        """The original cubic form: sets B1, B2 and clears the general coefficients."""
        self.B1, self.B2 = B1, B2
        self.set_magnetoelastic_general(((0, 0, 0), (0, 0, 0), (0, 0, 0)), (0, 0, 0))

    def set_magnetoelastic_hexagonal(self, b21, b22, b3, b4):
        """Hexagonal coupling (MAELAS convention, c axis along z), J/m³:
        E = b21 (m_z² - 1/3)(eps_xx + eps_yy) + b22 (m_z² - 1/3) eps_zz
            + b3 [ (m_x² - m_y²)(eps_xx - eps_yy)/2 + 2 m_x m_y eps_xy ]
            + 2 b4 (m_x m_z eps_xz + m_y m_z eps_yz).
        The -1/3 terms are written with m_x² + m_y² + m_z² = 1, so they become part of the
        coefficients; the energy, the field and the force are unchanged by that rewrite."""
        third = 1.0 / 3.0
        normal = (
            (0.5 * b3 - third * b21, -0.5 * b3 - third * b21, (1 - third) * b21),
            (-0.5 * b3 - third * b21, 0.5 * b3 - third * b21, (1 - third) * b21),
            (-third * b22, -third * b22, (1 - third) * b22),
        )
        self.set_magnetoelastic_general(normal, (b3, b4, b4))

    def magnetoelastic_coefficients(self):
        """(normal 3x3, shear 3) of the general form as uniform values, or None if any is non-uniform."""
        names = [n for row in self._ME_NORMAL for n in row] + ["Bs_xy", "Bs_xz", "Bs_yz"]
        params = [getattr(self, n) for n in names]
        if not all(p.is_uniform for p in params):
            return None
        v = [p.uniform_value for p in params]
        return (tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9])), tuple(v[9:12])

    # ----- POISSON SYSTEM ----------------------

    @property
    def poisson_system(self) -> PoissonSystem:
        """Get the poisson solver which computes the electric potential.
        
        See Also
        --------
        electrical_potential
        applied_potential, conductivity, conductivity_tensor
        """
        return PoissonSystem(self._impl.poisson_system)

    # ----- QUANTITIES ----------------------

    @property
    def torque(self) -> FieldQuantity:
        """Total torque on the magnetization (rad/s)."""
        return FieldQuantity(_cpp.torque(self._impl))

    @property
    def llg_torque(self) -> FieldQuantity:
        """Torque on the magnetization exerted by the total effective field (rad/s)."""
        return FieldQuantity(_cpp.llg_torque(self._impl))

    @property
    def damping_torque(self) -> FieldQuantity:
        """Torque used by the relax function (rad/s). This is the term in the
        Landau-Liftshitz-Gilbert torque with the damping factor α.
        
        See Also
        --------
        relax, llg_torque, alpha
        """
        return FieldQuantity(_cpp.damping_torque(self._impl))

    @property
    def spin_transfer_torque(self) -> FieldQuantity:
        """Spin-transfer torque contribution to dm/dt (rad/s).

        Matches mumax3 ``STTorque`` multiplied by ``gamma`` (mumax3 stores STTorque/γ₀).
        """
        return FieldQuantity(_cpp.spin_transfer_torque(self._impl))
    
    @property
    def max_torque(self) -> ScalarQuantity:
        """The maximum value of the torque over all cells (rad/s)."""
        return ScalarQuantity(_cpp.max_torque(self._impl))
    
    @property
    def demag_energy_density(self) -> FieldQuantity:
        """Energy density related to the demag field (J/m³).
        
        See Also
        --------
        demag_energy, Magnet.demag_field
        """
        return FieldQuantity(_cpp.demag_energy_density(self._impl))

    @property
    def demag_energy(self) -> ScalarQuantity:
        """Energy related to the demag field (J).
        
        See Also
        --------
        demag_energy_density, Magnet.demag_field
        """
        return ScalarQuantity(_cpp.demag_energy(self._impl))

    @property
    def anisotropy_field(self) -> FieldQuantity:
        """Anisotropic effective field term (T).
        
        See Also
        --------
        anisotropy_energy_density, anisotropy_energy
        """
        return FieldQuantity(_cpp.anisotropy_field(self._impl))

    @property
    def anisotropy_energy_density(self) -> FieldQuantity:
        """Energy density related to the magnetic anisotropy (J/m³).
        
        See Also
        --------
        anisotropy_energy, anisotropy_field
        """
        return FieldQuantity(_cpp.anisotropy_energy_density(self._impl))

    @property
    def anisotropy_energy(self) -> ScalarQuantity:
        """Energy related to the magnetic anisotropy (J).
        
        See Also
        --------
        anisotropy_energy_density, anisotropy_field
        """
        return ScalarQuantity(_cpp.anisotropy_energy(self._impl))

    @property
    def exchange_field(self) -> FieldQuantity:
        """Effective field of the exchange interaction (T).
        
        See Also
        --------
        exchange_energy_density, exchange_energy
        """
        return FieldQuantity(_cpp.exchange_field(self._impl))

    @property
    def exchange_energy_density(self) -> FieldQuantity:
        """Energy density related to the exchange interaction (J/m³).
        
        See Also
        --------
        exchange_energy, exchange_field
        """
        return FieldQuantity(_cpp.exchange_energy_density(self._impl))

    @property
    def exchange_energy(self) -> ScalarQuantity:
        """Energy related to the exchange interaction (J).

        See Also
        --------
        exchange_energy_density, exchange_field
        """
        return ScalarQuantity(_cpp.exchange_energy(self._impl))

    @property
    def max_angle(self) -> ScalarQuantity:
        """Maximal angle difference of the magnetization between exchange\
         coupled cells (rad)."""
        return ScalarQuantity(_cpp.max_angle(self._impl))

    @property
    def dmi_field(self) -> FieldQuantity:
        """Effective field of the Dzyaloshinskii-Moriya interaction (T).

        Returns a FieldQuantity which evaluates the effective field corresponding to the
        DMI energy density.

        Returns
        -------
        dmi_field : mumaxplus.FieldQuantity

        See Also
        --------
        dmi_energy_density, dmi_energy
        dmi_tensor
        """
        return FieldQuantity(_cpp.dmi_field(self._impl))

    @property
    def dmi_energy_density(self) -> FieldQuantity:
        r"""Energy density related to the Dzyaloshinskii-Moriya interaction (J/m³).

        Returns a FieldQuantity which evaluates the Dzyaloshinskii-Moriya energy
        density:

        .. math:: \varepsilon_{\text{DMI}} = \frac{1}{2} D_{ijk}
              \left[ m_j \frac{d}{dx_i} m_k - m_k \frac{d}{dx_i} m_j \right]

        Returns
        -------
        dmi_energy_density : mumaxplus.FieldQuantity

        See Also
        --------
        dmi_energy, dmi_field
        dmi_tensor
        """
        return FieldQuantity(_cpp.dmi_energy_density(self._impl))

    @property
    def dmi_energy(self) -> ScalarQuantity:
        """Energy related to the Dzyaloshinskii-Moriya interaction (J).

        Returns
        -------
        dmi_energy_density : ScalarQuantity

        See Also
        --------
        dmi_energy_density, dmi_field
        dmi_tensor
        """
        return ScalarQuantity(_cpp.dmi_energy(self._impl))
    
    @property
    def external_field(self) -> FieldQuantity:
        """Sum of external fields (T).
        
        See Also
        --------
        bias_magnetic_field
        """
        return FieldQuantity(_cpp.external_field(self._impl))

    @property
    def zeeman_energy_density(self) -> FieldQuantity:
        """Energy density related to external fields (J/m³).
        
        See Also
        --------
        zeeman_energy, external_field
        """
        return FieldQuantity(_cpp.zeeman_energy_density(self._impl))

    @property
    def zeeman_energy(self) -> ScalarQuantity:
        """Energy related to external fields (J).
        
        See Also
        --------
        zeeman_energy_density, external_field
        """
        return ScalarQuantity(_cpp.zeeman_energy(self._impl))

    @property
    def effective_field(self) -> FieldQuantity:
        """Sum of all effective field terms (T)."""
        return FieldQuantity(_cpp.effective_field(self._impl))

    @property
    def total_energy_density(self):
        """Energy density related to the total effective field (J/m³).
        
        See Also
        --------
        total_energy
        """
        return FieldQuantity(_cpp.total_energy_density(self._impl))

    @property
    def total_energy(self) -> ScalarQuantity:
        """Energy related to the total effective field (J).

        See Also
        --------
        total_energy_density
        """
        return ScalarQuantity(_cpp.total_energy(self._impl))

    @property
    def electrical_potential(self) -> FieldQuantity:
        """Electrical potential (V).

        Calculates the electrical potential with a Poisson solver, using the
        `applied_potential` and `conductivity(_tensor)`.
        
        See Also
        --------
        applied_potential, conductivity, conductivity_tensor
        poisson_system
        """
        return FieldQuantity(_cpp.electrical_potential(self._impl))

    @property
    def conductivity_tensor(self) -> FieldQuantity:
        r"""Conductivity tensor taking into account AMR (S/m).

        This quantity has six components (Cxx, Cyy, Czz, Cxy, Cxz, Cyz)
        which forms the symmetric conductivity tensor:

        .. math:: 
            \begin{bmatrix}
            Cxx & Cxy & Cxz \\
            Cxy & Cyy & Cyz \\
            Cxz & Cyz & Czz
            \end{bmatrix}

        See Also
        --------
        conductivity
        applied_potential, electrical_potential
        """
        return FieldQuantity(_cpp.conductivity_tensor(self._impl))

    @property
    def thermal_noise(self) -> FieldQuantity:
        """Thermal noise on the magnetization.
        
        See Also
        --------
        temperature
        """
        return FieldQuantity(_cpp.thermal_noise(self._impl))

    @property
    def full_magnetization(self) -> FieldQuantity:
        """Unnormalized magnetization (A/m).
        
        See Also
        --------
        magnetization, msat
        """
        return FieldQuantity(_cpp.full_magnetization(self._impl))

    # ----- SUBLATTICE QUANTITIES -----------

    @property
    def inhomogeneous_exchange_field(self) -> FieldQuantity:
        """Effective field of the inhomogeneous exchange interaction (T).
        This field is related to the antiferromagnetic exchange interaction
        between neighbouring cells.
        
        See Also
        --------
        inhomogeneous_exchange_energy_density, inhomogeneous_exchange_energy
        """
        return FieldQuantity(_cpp.inhomogeneous_exchange_field(self._impl))
    
    @property
    def homogeneous_exchange_field(self) -> FieldQuantity:
        """Effective field of the homogeneous exchange interaction (T).
        This field is related to the antiferromagnetic exchange interaction
        between spins in a single simulation cell.
        
        See Also
        --------
        homogeneous_exchange_energy_density, homogeneous_exchange_energy
        """
        return FieldQuantity(_cpp.homogeneous_exchange_field(self._impl))
    
    @property
    def inhomogeneous_exchange_energy_density(self) -> FieldQuantity:
        """Energy density related to the inhomogeneous exchange interaction (J/m³).
        This energy density is related to the antiferromagnetic exchange interaction
        between neighbouring cells.
        
        See Also
        --------
        inhomogeneous_exchange_field, inhomogeneous_exchange_energy
        """
        return FieldQuantity(_cpp.inhomogeneous_exchange_energy_density(self._impl))
    
    @property
    def homogeneous_exchange_energy_density(self) -> FieldQuantity:
        """Energy density related to the homogeneous exchange interaction (J/m³).
        This energy density is related to the antiferromagnetic exchange interaction
        between spins in a single simulation cell.
        
        See Also
        --------
        homogeneous_exchange_field, homogeneous_exchange_energy
        """
        return FieldQuantity(_cpp.homogeneous_exchange_energy_density(self._impl))

    @property
    def inhomogeneous_exchange_energy(self) -> ScalarQuantity:
        """Energy related to the inhomogeneous exchange interaction (J).
        This energy is related to the antiferromagnetic exchange interaction
        between neighbouring cells.
        
        See Also
        --------
        inhomogeneous_exchange_field, inhomogeneous_exchange_energy_density
        """
        return ScalarQuantity(_cpp.inhomogeneous_exchange_energy(self._impl))
    
    @property
    def homogeneous_exchange_energy(self) -> ScalarQuantity:
        """Energy related to the homogeneous exchange interaction (J).
        This energy is related to the antiferromagnetic exchange interaction
        between spins in a single simulation cell.
        
        See Also
        --------
        homogeneous_exchange_field, homogeneous_exchange_energy_density
        """
        return ScalarQuantity(_cpp.homogeneous_exchange_energy(self._impl))

    @property
    def homogeneous_dmi_field(self):
        """Effective field of the homogeneous DMI (T)."""
        return FieldQuantity(_cpp.homogeneous_dmi_field(self._impl))

    @property
    def homogeneous_dmi_energy_density(self):
        """Energy density related to the homogeneous DMI (J/m³)."""
        return FieldQuantity(_cpp.homogeneous_dmi_energy_density(self._impl))

    @property
    def homogeneous_dmi_energy(self):
        """Energy related to the homogeneous DMI (J)."""
        return ScalarQuantity(_cpp.homogeneous_dmi_energy(self._impl))

    # --- magnetoelasticity ---
    # all elasticity is found in the Magnet parent

    @property
    def magnetoelastic_field(self) -> FieldQuantity:
        """Magnetoelastic effective field due to effects of inverse
        magnetostriction (T).

        See Also
        --------
        B1, B2
        Magnet.strain_tensor, Magnet.rigid_norm_strain, Magnet.rigid_shear_strain
        magnetoelastic_force
        """
        return FieldQuantity(_cpp.magnetoelastic_field(self._impl))
    
    @property
    def magnetoelastic_energy_density(self) -> FieldQuantity:
        """Energy density related to magnetoelastic field (J/m³).

        See Also
        --------
        magnetoelastic_energy, magnetoelastic_field
        """
        return FieldQuantity(_cpp.magnetoelastic_energy_density(self._impl))
    
    @property
    def magnetoelastic_energy(self) -> ScalarQuantity:
        """Energy related to magnetoelastic field (J).

        See Also
        --------
        magnetoelastic_energy_density, magnetoelastic_field
        """
        return ScalarQuantity(_cpp.magnetoelastic_energy(self._impl))

    @property
    def magnetoelastic_force(self) -> FieldQuantity:
        """Magnetoelastic body force density due to magnetostriction effect (N/m³).

        See Also
        --------
        B1, B2
        Magnet.effective_body_force, magnetoelastic_field
        """
        return FieldQuantity(_cpp.magnetoelastic_force(self._impl))