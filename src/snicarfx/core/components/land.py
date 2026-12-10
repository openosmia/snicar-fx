"""
This file is part of the snicar-fx software package.

https://github.com/openosmia/snicar-fx

"""

import numpy as np
import xarray as xr


class LandColumn:
    """
    Compute and store the physical and optical properties of a land column
    (snow/ice layers) based on the YAML input file.

    Attributes
    ----------
    ROOT_PATH : str
        Path to the snicarfx module.
    _wavelengths : ndarray
        Wavelength array (m).
    nbr_wvl : int
        Number of wavelengths in the spectral grid.
    layer_type : list
        Identifier for the type of each layer (snow/ice).
    nbr_lyr : int
        Number of layers in the column.
    thickness_profile : list
        Thickness of each layer of the snow or ice column (m).
    density : list
        Density of snow/ice for each layer (kg/m3).
    rf_type : str
        Source of refractive index data.
    lwc : list
        Liquid water content fraction for each layer.
    ssa : list
        Specific surface area of snow or ice in each layer (m2/kg).
    sfc_val : float
        Albedo of underlying surface (wavelength independent).
    sfc : ndarray
        Albedo of underlying surface (wavelength dependent).
    n_expansion : int or None
        Order of expansion of the phase function (None for two-stream).
    ref_idx_re : ndarray
        Real part of the ice refractive index.
    ref_idx_im : ndarray
        Imaginary part of the ice refractive index.
    ref_idx_im_water : ndarray
        Imaginary part of the water refractive index.
    fl_r_dif_a : ndarray
        Spectral diffuse Fresnel coefficient for light coming from above.
    fl_r_dif_b : ndarray
        Spectral diffuse Fresnel coefficient for light coming from below.
    ss_alb : ndarray
        Spectral single scattering albedo of each layer.
    asm_prm : ndarray
        Spectral asymmetry parameter of each layer.
    tau : ndarray
        Spectral optical thickness of each layer.
    ext_cff : ndarray
        Spectral mass extinction coefficient of each layer (m2/kg).
    alpha : ndarray
        Spectral absorption coefficient of each layer (m-1).
    layer_mass : ndarray
        Mass per unit area of each layer (kg/m2).
    laps: dict
        Light absorbing particles included in the model configuration.
    lap_concentrations : ndarray
        Mass concentrations of LAPs per layer (kg/kg ice).
    lap_ss_alb : ndarray
        Wavelength-dependent single scattering albedo of each LAP.
    lap_asm_prm : ndarray
        Wavelength-dependent asymmetry parameter of each LAP.
    lap_ext_cff : ndarray
        Wavelength-dependent mass extinction coefficient of each LAP.
    legendre_moments: ndarray
        Moments of the Legendre expansion of the Henyey-Greenstein phase
        function.

    """

    def __init__(self, config):
        """
        Initialize the LandColumn class using model configuration inputs.

        This constructor extracts parameters from the given
        `config` object and then triggers calculations of optical properties
        of each layer.

        Parameters
        ----------
        config : Config
            An instance of the Config class containing model input data parsed
            from the YAML configuration file.
        """

        self.ROOT_PATH = config._ROOT_PATH
        self._wavelengths = config._wavelengths_land * 1e-9
        self.nbr_wvl = len(self._wavelengths)
        self.sfc_val = config.LAND.SFC
        self.layer_type = config.LAND.LAYER_TYPE
        self.nbr_lyr = len(self.layer_type)
        self.thickness_profile = config.LAND.THICKNESS
        self.density = config.LAND.DENSITY
        self.rf_type = config.LAND.RF_TYPE
        self.lwc = config.LAND.LWC
        self.ssa = config.LAND.SPECIFIC_SURFACE_AREA
        self.n_expansion = None

        if "two-stream" in config.SOLVER.TYPE:
            self.load_diffuse_fresnel_coeffs()
            self.set_diffuse_fresnel_coeffs()

        self.load_refractive_index()
        self.set_refractive_index()
        self.set_underlying_albedo()
        self.set_column_ops_without_laps()

        if config.LAND.LIGHT_ABSORBING_PARTICLES is not None:
            self.laps = config.LAND.LIGHT_ABSORBING_PARTICLES.root
            self.set_lap_properties()
            self.update_column_ops_with_laps()

        if "multi-stream" in config.SOLVER.TYPE:
            self.n_expansion = config.SOLVER.N_LEGENDRE_MOMENTS
            self.set_legendre_moments()

    def load_refractive_index(self):
        """
        Load high resolution refractive indices.

        """

        self.refidx_highres = xr.open_dataset(
            f"{self.ROOT_PATH}/data/refractive_indices/refractive_indices.nc"
        )

    def load_diffuse_fresnel_coeffs(self):
        """
        Load high resolution diffuse fresnel coefficients.

        """

        self.fresnel_diffuse_highres = xr.open_dataset(
            f"{self.ROOT_PATH}/data/fresnel_coefficients/fresnel_diffuse_coefficients.nc"
        )

    def set_underlying_albedo(self):
        """
        Set spectrally-defined underlying albedo.

        """

        self.sfc = np.ones(self.nbr_wvl) * self.sfc_val

    def set_refractive_index(self):
        """
        Set refractive indices.

        This method interpolates high-resolution ice/water refractive index
        to the required spectral resolution and selects de required source.
        """

        ref_idx_interp = self.refidx_highres.interp(wvl=self._wavelengths)
        self.ref_idx_re = ref_idx_interp[str("re_" + self.rf_type)].values
        self.ref_idx_im = ref_idx_interp[str("im_" + self.rf_type)].values
        self.ref_idx_im_water = ref_idx_interp["im_Row20"].values

    def set_diffuse_fresnel_coeffs(self):
        """
        Set diffuse Fresnel coefficients.

        This method interpolates high-resolution diffuse Fresnel reflection
        coefficients to the required spectral resolution.
        """
        fnl_interp = self.fresnel_diffuse_highres.interp(wvl=self._wavelengths)
        self.fl_r_dif_a = fnl_interp[str("R_dif_fa_ice_" + self.rf_type)].values
        self.fl_r_dif_b = fnl_interp[str("R_dif_fb_ice_" + self.rf_type)].values

    def load_legendre_moments_malinka2014(self):
        """
        Load and set diffuse Fresnel coefficients.

        This method loads high-resolution Legendre moments of the phase function
        from Malinka et al. 2014, and interpolates them to the required spectral
        resolution.
        """

        legendre_moments_malinka2014 = xr.open_dataset(
            f"{self.ROOT_PATH}/data/legendre_moments_CLD.nc"
        ).interp(wvl=self._wavelengths)

        return legendre_moments_malinka2014

    def set_column_ops_without_laps(self):
        """
        Compute optical properties of a clean snow/ice column (no particles).

        This method calculates wavelength-dependent extinction coefficients,
        single scattering albedo, asymmetry parameters, and optical thickness
        for each layer based on the input physical parameters and refractive
        indices. Different models are used depending on whether layers are made
        of snow grains in air or ice with air inclusions, but all use geometric
        optics approximation (grain/bubble larger than the wavelength).
        """

        self.layer_mass = np.array(self.density) * np.array(self.thickness_profile)
        self.ss_alb = np.ones((self.nbr_lyr, self.nbr_wvl))
        self.ext_cff = np.ones((self.nbr_lyr, self.nbr_wvl))
        self.alpha = np.ones((self.nbr_lyr, self.nbr_wvl))
        self.tau = np.ones((self.nbr_lyr, self.nbr_wvl))
        self.asm_prm = np.ones((self.nbr_lyr, self.nbr_wvl))

        for lyr in range(self.nbr_lyr):

            if self.layer_type[lyr] in [0, 3]:  # ice grains in air

                # Kokhanovsky 2001 geometric optics:
                # ext_coeff (m2 kg-1) = 2 * K / (V * rho) = 2 * SSA
                # 2 is ext efficiency, K is cross section, V is particle
                # volume and rho is particle density.f or convex grains,
                # cross section K = S / 4 with S the ice grain surface.

                self.ext_cff[lyr, :] = self.ssa[lyr] / 2

                self.tau[lyr, :] = self.layer_mass[lyr] * self.ext_cff[lyr, :]

                k_eq = (
                    self.lwc[lyr] * self.ref_idx_im_water
                    + (1 - self.lwc[lyr]) * self.ref_idx_im
                )

                self.alpha[lyr] = 4 * np.pi / (self._wavelengths) * (k_eq)

                # cf Eq. 7, 8 in Kokhanovsky 2024
                z = (
                    4
                    * np.pi
                    * k_eq
                    / (self._wavelengths)
                    * 3
                    / 2
                    * 4
                    / (self.ssa[lyr] * 917)
                )

                if self.layer_type[lyr] == 0:  # spheres
                    # Eq. 2.45 in Kokhanovsky 2001, Eq. 10 in Kokhanovsky 2024
                    eta = (
                        0.3639
                        + 1.676 * (self.ref_idx_re - 1)
                        - 1.6284 * (self.ref_idx_re - 1) ** 2
                    )
                    ginf = 1.008 - 0.11 * (self.ref_idx_re - 1)
                    g0 = 1.006 - 0.3641 * (self.ref_idx_re - 1)
                    self.asm_prm[lyr, :] = ginf - (ginf - g0) * np.exp(-z * eta)

                    # Table 5 from Kokhanovsky and Macke 1997
                    n_tab = [1.1, 1.2, 1.333, 1.4, 1.5, 1.6, 1.7]
                    b_tab = [1.11, 1.18, 1.24, 1.26, 1.29, 1.31, 1.33]
                    b = np.interp(self.ref_idx_re, n_tab, b_tab)

                elif self.layer_type[lyr] == 3:  # Robledano 2023 optical shape
                    self.asm_prm[lyr, :] = np.ones(self.nbr_wvl) * 0.815
                    b = self.ref_idx_re**2

                    # measurements only valid until 1400nm, so
                    # extrapolate them using spherical g beyond.
                    if np.max(self._wavelengths) >= 1.4e-6:
                        # find the closest index
                        idx_1400nm = np.argmin(abs(self._wavelengths - 1.4e-6))

                        # calculate spherical asymmetry param
                        eta = (
                            0.3639
                            + 1.676 * (self.ref_idx_re - 1)
                            - 1.6284 * (self.ref_idx_re - 1) ** 2
                        )
                        ginf = 1.008 - 0.11 * (self.ref_idx_re - 1)
                        g0 = 1.006 - 0.3641 * (self.ref_idx_re - 1)
                        asm_prm_spheres = ginf - (ginf - g0) * np.exp(-z * eta)

                        self.asm_prm[lyr, idx_1400nm:] = asm_prm_spheres[
                            idx_1400nm:
                        ] - abs(
                            self.asm_prm[lyr, idx_1400nm] - asm_prm_spheres[idx_1400nm]
                        )

                # Eq. 2.45 in Kokhanovsky 2001
                rho = 0.0123 + 0.1622 * (self.ref_idx_re - 1)
                # Eq. 6 in Kokhanovsky and Macke 1997
                phi = 2.0 / 3 * b / (1 - rho)
                # Eq. 7 in Kokhanovsky and Macke 1997 (ss_alb = (1-Cabs)/Cext)
                self.ss_alb[lyr, :] = 1 - 0.5 * (1 - rho) * (1 - np.exp(-z * phi))

            elif self.layer_type[lyr] in [1, 2, 5]:  # air inclusions in ice

                vlm_frac_ice = (self.density[lyr] - self.lwc[lyr] * 1000) / 917
                vlm_frac_air = 1 - self.lwc[lyr] - vlm_frac_ice

                eq_rds = (
                    3 * vlm_frac_air / (self.ssa[lyr] * self.density[lyr])
                )  # Eq from whicker

                sca_cff_vlm_air_bbl = np.ones(self.nbr_wvl) * 2 * 0.75 / (eq_rds)
                scattering_cff = sca_cff_vlm_air_bbl * vlm_frac_air / self.density[lyr]

                self.alpha[lyr] = (
                    4
                    * np.pi
                    / (self._wavelengths)
                    * (
                        (1 - self.lwc[lyr]) * self.ref_idx_im
                        + self.lwc[lyr] * self.ref_idx_im_water
                    )
                )

                if self.layer_type[lyr] < 5:
                    # Kokhanovsky 2002 - spherical bubbles
                    self.asm_prm[lyr, :] = 0.49274 + 0.44466 / (
                        0.69233 * np.sqrt(np.pi / 2)
                    ) * np.exp(-2 * ((1 / self.ref_idx_re - 1.04882) / 0.69233) ** 2)
                    self.asm_prm[lyr, :] = np.clip(self.asm_prm[lyr, :], 0, 1)

                elif self.layer_type[lyr] == 5:
                    self.asm_prm[lyr, :] = 0.85 * 0.97 - 0.5 * 0.03

                self.ss_alb[lyr, :] = scattering_cff / (
                    scattering_cff + self.alpha[lyr] / self.density[lyr]
                )

                self.ext_cff[lyr, :] = (
                    scattering_cff + self.alpha[lyr] / self.density[lyr]
                )

                self.tau[lyr, :] = self.ext_cff[lyr, :] * self.layer_mass[lyr]

            elif self.layer_type[lyr] == 4:  # random mixture with exponential CLD

                def t_diff(n):
                    n2, n3, n4, n5, n6 = n**2, n**3, n**4, n**5, n**6
                    return (
                        2
                        * (5 * n6 + 8 * n5 + 6 * n4 - 5 * n3 - n - 1)
                        / (3 * (n3 + n2 + n + 1) * (n4 - 1))
                        + (n2 * (n2 - 1) ** 2 / (n2 + 1) ** 3)
                        * np.log((n + 1) / (n - 1))
                        - (8 * n4 * (n4 + 1) / ((n4 - 1) ** 2 * (n2 + 1))) * np.log(n)
                    )

                self.alpha[lyr] = (
                    4
                    * np.pi
                    * (
                        (1 - self.lwc[lyr]) * self.ref_idx_im
                        + self.lwc[lyr] * self.ref_idx_im_water
                    )
                    / (self._wavelengths)
                )

                mean_chord = 4 / (917 * self.ssa[lyr])

                x = mean_chord * self.alpha[lyr] * self.ref_idx_re**2

                self.ss_alb[lyr, :] = 1 - (x * t_diff(self.ref_idx_re)) / (
                    x + t_diff(self.ref_idx_re)
                )

                self.ext_cff[lyr, :] = self.ssa[lyr] / 4

                self.tau[lyr, :] = self.ext_cff[lyr, :] * self.layer_mass[lyr]

    def load_lap_properties(self):
        """
        Load optical properties of light-absorbing particles (LAPs) and
        interpolate to the required wavelength.
        """

        # extrapolation here only for files in 205-4995nm to reach 200-5000nm
        data = {
            lap: xr.open_dataset(
                f"{self.ROOT_PATH}/data/light_absorbing_particles/" + cfg.FILE
            ).interp(wvl=self._wavelengths, kwargs={"fill_value": "extrapolate"})
            for lap, cfg in self.laps.items()
        }

        return data

    def set_lap_properties(self):
        """
        Set optical properties of light-absorbing particles (LAPs).

        This method sets the properties of each LAP defined in the input
        configuration, converting their concentrations to consistent units,
        and interpolating their properties to the required spectral grid.
        """

        self.lap_concentrations = (
            np.array([obj.CONC for obj in self.laps.values()]) * 1e-9
        ).T

        lap_properties = self.load_lap_properties()

        self.lap_ss_alb = np.vstack(
            [lap_properties[lap]["ss_alb"].values for lap, cfg in self.laps.items()]
        )
        self.lap_asm_prm = np.vstack(
            [lap_properties[lap]["asm_prm"].values for lap, cfg in self.laps.items()]
        )
        self.lap_ext_cff = np.vstack(
            [
                lap_properties[lap]["ext_cff_mss"].values
                for lap, cfg in self.laps.items()
            ]
        )

    def update_column_ops_with_laps(self):
        """
        Update the optical properties of the snow/ice column to account for
        the effect of light-absorbing particles.

        This method computes the combined optical properties of the snow/ice
        matrix and the embedded LAPs.
        """

        lap_mass = np.array(self.layer_mass)[:, np.newaxis] * self.lap_concentrations
        self.layer_mass = self.layer_mass - np.sum(lap_mass, axis=1)

        mac_laps = self.lap_ext_cff * (1 - self.lap_ss_alb)
        tau_all_laps = lap_mass @ self.lap_ext_cff
        scattering_all_laps = lap_mass @ (self.lap_ext_cff * self.lap_ss_alb)
        asm_scattering_all_laps = lap_mass @ (
            self.lap_ext_cff * self.lap_ss_alb * self.lap_asm_prm
        )
        alpha_laps = self.lap_concentrations @ mac_laps * 917
        self.alpha = self.alpha + alpha_laps

        for lyr in range(self.nbr_lyr):

            if self.layer_type[lyr] in [0, 1, 2, 3, 5]:  # use SNICAR mixing

                tau_nolaps = self.ext_cff[lyr, :] * self.layer_mass[lyr]
                scattering_nolaps = self.ss_alb[lyr, :].copy() * tau_nolaps
                asm_scattering_nolaps = self.asm_prm[lyr, :].copy() * scattering_nolaps

                self.tau[lyr, :] = tau_nolaps + tau_all_laps[lyr, :]

                self.ss_alb[lyr, :] = (1 / self.tau[lyr, :]) * (
                    scattering_all_laps[lyr, :] + scattering_nolaps
                )

                self.asm_prm[lyr, :] = (
                    1 / (self.tau[lyr, :] * self.ss_alb[lyr, :])
                ) * (asm_scattering_all_laps[lyr, :] + (asm_scattering_nolaps))

            elif self.layer_type[lyr] == 4:

                def t_diff(n):
                    n2, n3, n4, n5, n6 = n**2, n**3, n**4, n**5, n**6
                    return (
                        2
                        * (5 * n6 + 8 * n5 + 6 * n4 - 5 * n3 - n - 1)
                        / (3 * (n3 + n2 + n + 1) * (n4 - 1))
                        + (n2 * (n2 - 1) ** 2 / (n2 + 1) ** 3)
                        * np.log((n + 1) / (n - 1))
                        - (8 * n4 * (n4 + 1) / ((n4 - 1) ** 2 * (n2 + 1))) * np.log(n)
                    )

                mean_chord = 4 / (917 * self.ssa[lyr])

                x = mean_chord * self.alpha[lyr] * self.ref_idx_re**2

                self.ss_alb[lyr, :] = 1 - (x * t_diff(self.ref_idx_re)) / (
                    x + t_diff(self.ref_idx_re)
                )

                self.tau[lyr, :] = (
                    self.ext_cff[lyr, :] * self.layer_mass[lyr] + tau_all_laps[lyr, :]
                )

    def set_legendre_moments(self):
        """
        Set Legendre moments used in the expansion of the phase function.

        This method computes the Legendre expansion coefficients of the
        Henyey-Greenstein phase function.
        """

        self.legendre_moments = np.zeros(
            (self.n_expansion + 2, self.nbr_lyr, self.nbr_wvl)
        )

        single_hg_layers = np.where(np.array(self.layer_type) < 4)[0]
        double_hg_layers = np.where(np.array(self.layer_type) == 5)[0]
        cld_layers = np.where(np.array(self.layer_type) == 4)[0]

        if len(single_hg_layers) > 0:

            self.legendre_moments[:, single_hg_layers, :] = (
                self.asm_prm[None, single_hg_layers, :]
                ** np.arange(self.n_expansion + 2)[:, None, None]
            )

        if len(double_hg_layers) > 0:

            g1 = np.ones_like(self.asm_prm) * 0.85
            g2 = np.ones_like(self.asm_prm) * -0.5
            f = 0.97

            self.legendre_moments[:, double_hg_layers, :] = (
                f
                * g1[None, double_hg_layers, :]
                ** np.arange(self.n_expansion + 2)[:, None, None]
                + (1 - f)
                * g2[None, double_hg_layers, :]
                ** np.arange(self.n_expansion + 2)[:, None, None]
            )

        if len(cld_layers) > 0:

            legendre_moments_data = self.load_legendre_moments_malinka2014()

            r_in_l_moments = legendre_moments_data[f"r_in_l_{self.rf_type}"].values
            r_out_l_moments = legendre_moments_data[f"r_out_l_{self.rf_type}"].values
            t_out_l_moments = legendre_moments_data[f"t_out_l_{self.rf_type}"].values

            for expansion_order in range(self.n_expansion + 2):
                for lyr in cld_layers:
                    mean_chord = 4 / (917 * self.ssa[lyr])
                    denom = (
                        1.0
                        + self.alpha[lyr, :] * mean_chord
                        - r_in_l_moments[expansion_order, :]
                    )
                    scattering_term = t_out_l_moments[expansion_order, :] ** 2 / denom
                    self.legendre_moments[expansion_order, lyr, :] = (
                        1.0 / self.ss_alb[lyr, :]
                    ) * (
                        r_out_l_moments[expansion_order, :]
                        + (1.0 / self.ref_idx_re**2) * scattering_term
                    )

            # asymmetry parameter (! accounting for diffraction, not used
            # in the phase function)
            self.asm_prm[cld_layers, :] = (
                self.legendre_moments[1, cld_layers, :] + 1
            ) / 2
