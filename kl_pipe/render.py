"""
Rendering configuration for k-space intensity model rendering.

``RenderConfig`` controls FFT grid sizing: oversample factor, padding,
and folding/maxk thresholds. It can be auto-computed from model
parameters (standalone renders) or pre-built from prior bounds
(JIT-compatible inference).

The primary use case is inference with a static PSF and pixel response,
where the grid is determined once at setup time from the worst-case
prior bounds and frozen for all MCMC samples.

Trade-off: smaller ``cosi`` in priors → larger worst-case maxk →
larger FFT grid → slower inference per sample. Document this when
setting up inference tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import jax
import numpy as np

if TYPE_CHECKING:
    from kl_pipe.dispersion import GrismPars
    from kl_pipe.model import IntensityModel
    from kl_pipe.parameters import ImagePars
    from kl_pipe.pixel import PixelResponse
    from kl_pipe.priors import PriorDict
    from kl_pipe.source import SourceModel


@dataclass(frozen=True)
class RenderConfig:
    """K-space rendering grid parameters.

    Controls FFT grid sizing for intensity model rendering. Auto-computed
    from ``model.maxk``/``model.stepk`` when not provided. Pre-built from
    prior bounds for JIT-compatible inference.

    Parameters
    ----------
    oversample : int
        K-grid oversampling factor (spatial). Extends effective Nyquist to
        ``oversample × π / pixel_scale``. Derived from ``effective_maxk``
        when using factory methods.
    pad_factor : int
        FFT zero-padding factor for anti-aliasing. Default 2.
    folding_threshold : float
        Maximum flux fraction allowed to fold (alias) due to DFT periodic
        boundaries. Controls ``stepk``. Default 5e-3.
    maxk_threshold : float
        FT amplitude threshold for maxk computation. Default 1e-3.
    spectral_oversample : int
        Wavelength sub-bin count for cube assembly in
        ``SourceModel.build_cube`` / ``render_grism``. Default 15; the
        former default of 5 was found to produce parameter bias 5-25x
        ``sigma_Fisher`` at SNR=10000 for spectrally-sensitive params
        (see ``docs/oversampling_convergence.md``). osf=15 reduces that to
        ~sigma_Fisher; cube-pixel convergence at osf=15 vs osf=25 is
        <1e-3. Cost scales linearly with osf. Only consulted when the
        obs (or render_grism caller) does not pass an explicit value,
        and only when ``spectral_method='oversample'``. Applies to
        grism obs only; ignored for image/velocity obs that carry
        RenderConfig.
    spectral_method : str
        Spectral bin-integration method for cube assembly: ``'erf'``
        (default; exact analytic Gaussian bin integrals, no spectral
        discretization error, ``spectral_oversample`` ignored) or
        ``'oversample'`` (midpoint fine-grid sampling controlled by
        ``spectral_oversample``; retained for convergence/comparison
        studies). Applies to grism obs only.
    psf_mode : str
        Where the (wavelength-independent) PSF convolution is applied in
        the grism pathway: ``'post_dispersion'`` (default; disperse the
        raw cube, then one exact padded convolution of the 2D dispersed
        image — mathematically identical up to bounded stamp-boundary
        truncation terms) or
        ``'per_slice'`` (convolve every wavelength slice before
        dispersion; the general reference path, required for future
        wavelength-dependent PSFs). Applies to grism obs only.
    cube_mode : str
        Cube-sharing strategy across grism observations of the same
        emission-line complex (roll angles): ``'shared'`` (default; build
        one celestial-frame cube per compatible group, fuse each obs's
        roll rotation into the dispersion sampling — exact change of
        variables, requires ``psf_mode='post_dispersion'`` for multi-obs
        groups) or ``'per_roll'`` (reference path; every obs rebuilds its
        own detector-frame cube with rotated parameters). Applies to
        grism obs only.
    dispersal_method : str
        Grism dispersal pathway: ``'analytic'`` (default; each
        spaxel's line flux is spread along the dispersion axis by an
        exact erf/exp profile and the flat continuum by an exact trace
        kernel, so accuracy does not depend on
        ``n_lambda``/``slice_width_kms``) or ``'slice'``
        (wavelength-grid cube + shift-and-add ``disperse_cube``; the
        reference path, required for a per-slice PSF or a rotated
        dispersion axis). The analytic path needs
        ``psf_mode='post_dispersion'`` and axis-aligned dispersion;
        rolled obs are supported and render independently (no shared
        cube). Applies to grism obs only.
    line_window_halfwidth : int, optional
        Static half-width, in fine pixels, of the window each spaxel's
        line flux is spread over on the analytic path. Must cover
        ``max|xi| + ~4 sigma_s`` over the sampled parameter space. When
        None, standalone renders size it from the concrete parameter
        values at call time; jitted/inference use must set it
        explicitly.
    line_window_mode : str
        ``'global'`` (default): every spaxel deposits over the same
        ``+/- line_window_halfwidth`` taps around its own column and the
        deposits are collected by a fixed gather. ``'local'``: each spaxel
        deposits over ``+/- line_window_halfwidth`` taps around
        ``round(xi)``, its own footprint centre, via scatter-add; the
        half-width then only has to cover the profile width (six sigma plus
        the tent support), not the centre offset, so it is about half the
        global one at production settings. Both modes agree to the size of
        the dropped tail (below 1e-9 of the peak). Analytic path only.
    line_kernel : str
        Interpolation kernel along the dispersion axis, used by the
        analytic line deposit, the continuum trace kernel and the slice
        path's per-slice resampling: ``'keys6'`` (default; Keys 1981
        6-point cubic convolution, reproduces cubics so it adds no line
        broadening) or ``'tent'`` (linear interpolation; adds (fine px)^2/6
        of variance along the dispersion axis only, which broadens
        sigma_v and acts as an anisotropic, shear-like blur; kept so
        earlier runs reproduce). Grism obs only.
    continuum_fills_stamp : bool
        Spectral extent of the flat stellar continuum trace. ``True``
        (default) disperses the continuum over a window wide enough to
        fill the stamp along the dispersion axis, matching a real slitless
        grism where the continuum trace spans the whole bandpass (hundreds
        of pixels) and the stamp is a tiny window on it: within the stamp
        the continuum is a smooth stripe with no interior edges. ``False``
        disperses the continuum only over the emission line's velocity
        window (the legacy behavior), which truncates the continuum to a
        box narrower than the stamp and leaves sharp trace edges inside
        it. Applies to grism obs only; the line term is unaffected either
        way.
    effective_maxk : float, optional
        Computed effective maxk for the full rendering chain
        (profile × pixel × PSF). None if not yet computed.
    stepk : float, optional
        Computed minimum k-spacing for flux containment. None if not yet
        computed.
    """

    oversample: int = 1
    pad_factor: int = 2
    folding_threshold: float = 5e-3
    maxk_threshold: float = 1e-3
    spectral_oversample: int = 15
    spectral_method: str = 'erf'
    psf_mode: str = 'post_dispersion'
    cube_mode: str = 'shared'
    dispersal_method: str = 'analytic'
    line_window_halfwidth: Optional[int] = None
    line_window_mode: str = 'global'
    line_kernel: str = 'keys6'
    continuum_fills_stamp: bool = True
    effective_maxk: Optional[float] = None
    stepk: Optional[float] = None

    def __post_init__(self):
        if (
            not isinstance(self.oversample, (int, np.integer))
            or self.oversample < 1
            or self.oversample % 2 == 0
        ):
            raise ValueError(
                f"oversample must be a positive odd integer, got "
                f"{self.oversample!r}. Odd is required so the fine grid has "
                f"a cell centered on every coarse pixel: both the PSF kernel "
                f"centering (precompute_psf_fft) and the post-dispersion "
                f"pixel-response readout (which samples the sinc-integrated "
                f"field at coarse pixel centers) rely on that alignment."
            )
        if self.spectral_method not in ('erf', 'oversample'):
            raise ValueError(
                f"spectral_method must be 'erf' or 'oversample', got "
                f"{self.spectral_method!r}"
            )
        if self.psf_mode not in ('post_dispersion', 'per_slice'):
            raise ValueError(
                f"psf_mode must be 'post_dispersion' or 'per_slice', got "
                f"{self.psf_mode!r}"
            )
        if self.cube_mode not in ('shared', 'per_roll'):
            raise ValueError(
                f"cube_mode must be 'shared' or 'per_roll', got " f"{self.cube_mode!r}"
            )
        if self.dispersal_method not in ('slice', 'analytic'):
            raise ValueError(
                f"dispersal_method must be 'slice' or 'analytic', got "
                f"{self.dispersal_method!r}"
            )
        if self.line_window_mode not in ('global', 'local'):
            raise ValueError(
                f"line_window_mode must be 'global' or 'local', got "
                f"{self.line_window_mode!r}"
            )
        if self.line_kernel not in ('keys6', 'tent'):
            raise ValueError(
                f"line_kernel must be 'keys6' or 'tent', got {self.line_kernel!r}"
            )
        if self.line_window_halfwidth is not None and (
            not isinstance(self.line_window_halfwidth, (int, np.integer))
            or self.line_window_halfwidth < 1
        ):
            raise ValueError(
                f"line_window_halfwidth must be a positive int or None, got "
                f"{self.line_window_halfwidth!r}"
            )
        if not isinstance(self.continuum_fills_stamp, bool):
            raise ValueError(
                f"continuum_fills_stamp must be a bool, got "
                f"{self.continuum_fills_stamp!r}"
            )

    @classmethod
    def for_model(
        cls,
        model: 'IntensityModel',
        params: dict,
        pixel_scale: float,
        pixel_response: 'PixelResponse' = None,
        psf=None,
        folding_threshold: float = 5e-3,
        maxk_threshold: float = 1e-3,
    ) -> 'RenderConfig':
        """Compute RenderConfig from specific model parameters.

        For standalone renders where theta is known. Computes maxk/stepk
        from the given params and derives oversample/pad_factor.

        Parameters
        ----------
        model : IntensityModel
            Model with ``maxk`` and ``stepk`` methods.
        params : dict
            Profile parameters (must include scale length and ``cosi``).
        pixel_scale : float
            Coarse pixel scale (arcsec/pixel).
        pixel_response : PixelResponse, optional
            Pixel response function.
        psf : galsim.GSObject, optional
            PSF profile.
        folding_threshold : float
            Max flux folding fraction. Default 5e-3.
        maxk_threshold : float
            FT amplitude threshold. Default 1e-3.
        """
        eff_maxk = compute_effective_maxk(
            model,
            params,
            pixel_response=pixel_response,
            psf=psf,
            threshold=maxk_threshold,
        )
        stepk = model.stepk(params, folding_threshold=folding_threshold)
        oversample = _oversample_from_maxk(eff_maxk, pixel_scale)

        return cls(
            oversample=oversample,
            pad_factor=2,
            folding_threshold=folding_threshold,
            maxk_threshold=maxk_threshold,
            effective_maxk=eff_maxk,
            stepk=stepk,
        )

    @classmethod
    def for_priors(
        cls,
        model: 'IntensityModel',
        priors: 'PriorDict',
        pixel_scale: float,
        pixel_response: 'PixelResponse' = None,
        psf=None,
        folding_threshold: float = 5e-3,
        maxk_threshold: float = 1e-3,
    ) -> 'RenderConfig':
        """Compute worst-case RenderConfig from prior bounds.

        For JIT-compatible inference. Evaluates at the prior extremes
        that produce the most demanding grid: smallest scale length ×
        smallest cosi (highest maxk), largest scale length (smallest stepk).

        Parameters
        ----------
        model : IntensityModel
            Model with ``maxk`` and ``stepk`` methods.
        priors : PriorDict
            Prior specifications.
        pixel_scale : float
            Coarse pixel scale.
        pixel_response : PixelResponse, optional
            Pixel response function.
        psf : galsim.GSObject, optional
            PSF profile.
        folding_threshold : float
            Max flux folding. Default 5e-3.
        maxk_threshold : float
            FT amplitude threshold. Default 1e-3.
        """
        worst_maxk_params, worst_stepk_params = _extract_worst_case_params(
            model, priors
        )

        try:
            eff_maxk = compute_effective_maxk(
                model,
                worst_maxk_params,
                pixel_response=pixel_response,
                psf=psf,
                threshold=maxk_threshold,
            )
        except (KeyError, NotImplementedError):
            eff_maxk = np.pi / pixel_scale  # fallback: Nyquist

        try:
            stepk = model.stepk(worst_stepk_params, folding_threshold=folding_threshold)
        except (KeyError, NotImplementedError):
            stepk = np.pi / (5.0 * pixel_scale)  # fallback

        oversample = _oversample_from_maxk(eff_maxk, pixel_scale)

        return cls(
            oversample=oversample,
            pad_factor=2,
            folding_threshold=folding_threshold,
            maxk_threshold=maxk_threshold,
            effective_maxk=eff_maxk,
            stepk=stepk,
        )

    @classmethod
    def for_grism_priors(
        cls,
        intensity_model: 'IntensityModel',
        velocity_model: 'VelocityModel',
        intensity_priors: 'PriorDict',
        velocity_priors: 'PriorDict',
        sigma_v_min: float,
        coarse_pixel_scale: float,
        psf=None,
        folding_threshold: float = 5e-3,
        maxk_threshold: float = 1e-3,
        min_oversample: int = 5,
    ) -> 'RenderConfig':
        """Compute worst-case ``RenderConfig`` for one emission line's grism
        cube fine-grid sizing.

        Uses the Minkowski-sum bandwidth bound derived in
        ``docs/notes/grism_cube_bandwidth.tex``: the cube-slice
        ``M = I * G`` has support up to ``maxk(I) + maxk(G)`` (Minkowski sum
        of supports of the convolved FTs), bounded above by the PSF cutoff
        when PSF is present. No pixel-response factor (post-dispersion only).

        Parameters
        ----------
        intensity_model : IntensityModel
            Emission line's spatial intensity model.
        velocity_model : VelocityModel
            Velocity model providing ``grad_bandwidth(params)``.
        intensity_priors : PriorDict
            Prior specifications keyed by ``intensity_model.PARAMETER_NAMES``.
        velocity_priors : PriorDict
            Prior specifications keyed by ``velocity_model.PARAMETER_NAMES``.
        sigma_v_min : float
            Lower prior bound on intrinsic kinematic dispersion (km/s). The
            worst-case (narrowest line) value.
        coarse_pixel_scale : float
            Coarse detector pixel scale (arcsec).
        psf : galsim.GSObject, optional
            PSF profile for per-slice damping. Passed through to
            ``compute_effective_maxk_grism``.
        folding_threshold : float
            Max flux folding for ``stepk`` (default 5e-3); same convention as
            ``for_priors``.
        maxk_threshold : float
            FT amplitude threshold for the maxk product walk (default 1e-3).

        Returns
        -------
        RenderConfig
            With ``oversample``, ``effective_maxk``, ``stepk`` derived from
            the worst-case bandwidth.
        """
        int_worst_maxk, int_worst_stepk = _extract_worst_case_params(
            intensity_model, intensity_priors
        )
        vel_worst, _ = _extract_worst_case_params(velocity_model, velocity_priors)

        try:
            grad_v_max = velocity_model.grad_bandwidth(vel_worst)
        except KeyError:
            # velocity priors missing one of (vcirc, rscale, cosi) -- assume
            # no velocity-modulation bandwidth contribution
            grad_v_max = 0.0

        try:
            eff_maxk = compute_effective_maxk_grism(
                intensity_model,
                int_worst_maxk,
                sigma_v_min,
                grad_v_max,
                psf=psf,
                threshold=maxk_threshold,
            )
        except (KeyError, NotImplementedError):
            eff_maxk = np.pi / coarse_pixel_scale  # fallback: coarse Nyquist

        try:
            stepk = intensity_model.stepk(
                int_worst_stepk, folding_threshold=folding_threshold
            )
        except (KeyError, NotImplementedError):
            stepk = np.pi / (5.0 * coarse_pixel_scale)  # fallback

        # the bandwidth bound only controls aliasing. Dispersal
        # interpolation and the pixel readout carry a separate grid
        # discretization error that measurably biases inferred parameters
        # at oversample 3, so the derived value is floored (default 5).
        # Callers preferring speed can pass an explicit RenderConfig.
        oversample = max(
            min_oversample, _oversample_from_maxk(eff_maxk, coarse_pixel_scale)
        )

        return cls(
            oversample=oversample,
            pad_factor=2,
            folding_threshold=folding_threshold,
            maxk_threshold=maxk_threshold,
            effective_maxk=eff_maxk,
            stepk=stepk,
        )

    def __repr__(self) -> str:
        parts = [
            f'oversample={self.oversample}',
            f'pad_factor={self.pad_factor}',
            f'spectral_method={self.spectral_method}',
        ]
        if self.spectral_method == 'oversample':
            parts.append(f'spectral_oversample={self.spectral_oversample}')
        if self.psf_mode != 'post_dispersion':
            parts.append(f'psf_mode={self.psf_mode}')
        if self.cube_mode != 'shared':
            parts.append(f'cube_mode={self.cube_mode}')
        if self.dispersal_method != 'analytic':
            parts.append(f'dispersal_method={self.dispersal_method}')
        if self.line_window_halfwidth is not None:
            parts.append(f'line_window_halfwidth={self.line_window_halfwidth}')
        if self.line_window_mode != 'global':
            parts.append(f'line_window_mode={self.line_window_mode!r}')
        if self.line_kernel != 'keys6':
            parts.append(f'line_kernel={self.line_kernel!r}')
        if self.effective_maxk is not None:
            parts.append(f'effective_maxk={self.effective_maxk:.1f}')
        if self.stepk is not None:
            parts.append(f'stepk={self.stepk:.4f}')
        return f"RenderConfig({', '.join(parts)})"


# ============================================================================
# JAX pytree registration
# ============================================================================
# All fields are static aux — no traced children.


def _render_config_flatten(rc):
    return (), (
        rc.oversample,
        rc.pad_factor,
        rc.folding_threshold,
        rc.maxk_threshold,
        rc.spectral_oversample,
        rc.spectral_method,
        rc.psf_mode,
        rc.cube_mode,
        rc.dispersal_method,
        rc.line_window_halfwidth,
        rc.line_window_mode,
        rc.continuum_fills_stamp,
        rc.effective_maxk,
        rc.stepk,
        rc.line_kernel,
    )


def _render_config_unflatten(aux, children):
    return RenderConfig(
        oversample=aux[0],
        pad_factor=aux[1],
        folding_threshold=aux[2],
        maxk_threshold=aux[3],
        spectral_oversample=aux[4],
        spectral_method=aux[5],
        psf_mode=aux[6],
        cube_mode=aux[7],
        dispersal_method=aux[8],
        line_window_halfwidth=aux[9],
        line_window_mode=aux[10],
        continuum_fills_stamp=aux[11],
        effective_maxk=aux[12],
        stepk=aux[13],
        line_kernel=aux[14],
    )


jax.tree_util.register_pytree_node(
    RenderConfig, _render_config_flatten, _render_config_unflatten
)


# ============================================================================
# Grid computation utilities
# ============================================================================


def compute_effective_maxk(
    model,
    params: dict,
    pixel_response=None,
    psf=None,
    threshold: float = 1e-3,
) -> float:
    """Compute effective maxk for the full rendering chain.

    Scans wavenumbers from 0 to ``model.maxk(params, threshold)`` and
    returns the largest k where the product
    ``|profile_FT(k) × pixel_FT(k) × PSF_FT(k)|`` remains above ``threshold``.

    Includes whatever factors are present (profile + any of pixel/PSF).
    The product approach is correct for grid sizing: at the min of any two
    individual maxks, both factors are at most threshold, so their product
    is at most threshold² — meaning the product crosses below threshold
    well *before* either single factor.

    PSF FT evaluated at ``(kx=0, ky=k)`` -- assumes radially symmetric PSF
    (true for all common GalSim PSFs: Gaussian, Moffat, Airy without
    anisotropy). For asymmetric PSFs, this is the radial slice along the
    +ky direction, a defensible bandlimit proxy.

    Parameters
    ----------
    model : IntensityModel
        Model with ``maxk(params, threshold)`` and ``_ft_envelope(k, params)``
        methods.
    params : dict
        Profile parameters (must include scale length and ``cosi``).
    pixel_response : PixelResponse, optional
        Any subclass implementing ``ft_radial(k)``.
    psf : galsim.GSObject, optional
        PSF profile. Folded into the product scan via ``psf.kValue``.
    threshold : float
        FT amplitude threshold.

    Returns
    -------
    float
        Effective maxk in rad/arcsec.
    """
    # bare profile maxk as scan upper bound
    profile_maxk = model.maxk(params, threshold=threshold)

    if not hasattr(model, '_ft_envelope'):
        # model doesn't provide forward FT eval; fall back to bare maxk
        # (further tightened by PSF if present).
        if psf is not None:
            profile_maxk = min(profile_maxk, float(psf.maxk))
        return profile_maxk

    n_scan = 500
    # scan from 0 (not 0.1) so degenerate small-profile cases don't return
    # 0.1 > profile_maxk.
    k_scan = np.linspace(0.0, profile_maxk, n_scan)

    # build the product scan from whichever factors are present
    product = np.array([model._ft_envelope(k, params) for k in k_scan])

    if pixel_response is not None:
        product = product * np.asarray(pixel_response.ft_radial(k_scan))

    if psf is not None:
        import galsim

        psf_ft = np.array(
            [abs(psf.kValue(galsim.PositionD(0.0, float(k)))) for k in k_scan]
        )
        # kValue beyond the profile's own band limit (psf.maxk) is
        # interpolation noise, not signal: pupil-plane PSFs (e.g.
        # galsim.roman getPSF) are backed by interpolated images whose
        # kValue sidelobes bounce back above threshold past the physical
        # aperture cutoff, which would inflate the scan result and demand
        # absurd oversampling. Treat the FT as zero past maxk.
        psf_ft = np.where(k_scan <= float(psf.maxk), psf_ft, 0.0)
        product = product * psf_ft

    above = k_scan[product > threshold]
    if len(above) == 0:
        # the DC term (k=0) of a flux-normalized profile x pixel x PSF product
        # is ~1, so it must exceed threshold; an empty result means one factor
        # is not normalized (a real bug). Returning 0 would silently undersize
        # the FFT grid and alias the render -- raise loudly instead.
        raise ValueError(
            f"effective-maxk scan found no k with product > threshold "
            f"({threshold:g}); DC product={product[0]:g} (expected ~1 for a "
            f"flux-normalized profile x pixel x PSF). Model "
            f"{type(model).__name__!r} _ft_envelope, pixel_response, or PSF is "
            f"likely not normalized. params={params}"
        )
    return float(above[-1])


def compute_effective_maxk_grism(
    intensity_model,
    intensity_params: dict,
    sigma_v: float,
    grad_v_max: float,
    psf=None,
    threshold: float = 1e-3,
) -> float:
    """Effective maxk for one emission line's grism cube fine-grid sizing.

    The cube-slice intensity at fixed wavelength is
    ``M(x, y) = I(x, y) * G(x, y)`` (pointwise product). By the FT
    convolution theorem, ``FT[M] = FT[I] (*) FT[G]`` (convolution in
    k-space), and the support of the convolution is the Minkowski sum of
    supports: ``maxk(M) = maxk(I) + maxk(G)``. The cube slice is then
    convolved with the PSF in real space, so ``FT[Conv[M, PSF]] = FT[M] *
    FT[PSF]`` (multiplication). The effective post-PSF bandwidth is bounded
    by the smaller of:

    - the cube-slice bandwidth ``maxk(I) + maxk(G)``, and
    - the largest k below which the PSF FT remains above threshold.

    No pixel-response factor is included: the grism rendering chain applies
    the detector BoxPixel sinc post-dispersion (on the dispersed 2D
    observable), not per cube-slice cell. See
    ``docs/notes/grism_cube_bandwidth.tex`` for the derivation.

    Parameters
    ----------
    intensity_model : IntensityModel
        The emission line's spatial intensity model. Must expose
        ``maxk(params, threshold)``.
    intensity_params : dict
        Worst-case intensity parameters (typically the output of
        ``_extract_worst_case_params(intensity_model, priors)[0]``).
    sigma_v : float
        Worst-case (minimum) intrinsic kinematic dispersion sigma_v in km/s.
    grad_v_max : float
        Worst-case maximum ``|grad v_LOS|`` in km/s/arcsec across the
        spatial domain. From ``velocity_model.grad_bandwidth(params)``
        at worst-case velocity parameters.
    psf : galsim.GSObject, optional
        PSF profile. Damps the post-cube product at high k via ``psf.kValue``.
    threshold : float
        FT amplitude threshold. Default 1e-3.

    Returns
    -------
    float
        Effective maxk in rad/arcsec.

    Raises
    ------
    ValueError
        If the PSF FT never exceeds ``threshold`` (including at k=0), which
        indicates a non-normalized PSF rather than a legitimate bandwidth.
    """
    if sigma_v <= 0:
        raise ValueError(
            f"sigma_v must be positive (got {sigma_v}); the velocity-modulated "
            f"Gaussian factor is ill-defined at sigma_v = 0"
        )

    # cube-slice bandwidth bound (Minkowski sum of supports of FT[I] and FT[G])
    k_I = intensity_model.maxk(intensity_params, threshold=threshold)
    if grad_v_max > 0:
        k_G = np.sqrt(-2.0 * np.log(threshold)) * grad_v_max / sigma_v
    else:
        # uniform velocity field -> G has no spatial dependence -> no bandwidth
        # contribution from the modulation factor
        k_G = 0.0
    k_cube_bare = k_I + k_G

    if psf is None:
        return float(k_cube_bare)

    # PSF damping: post-PSF amplitude at k is bounded by FT[PSF](k). Find the
    # largest k <= k_cube_bare at which FT[PSF] remains above threshold.
    # The scan stops at the PSF's own band limit (psf.maxk): kValue beyond it
    # is interpolation noise, not signal -- pupil-plane PSFs (e.g.
    # galsim.roman getPSF) are backed by interpolated images whose kValue
    # sidelobes bounce back above threshold past the physical aperture
    # cutoff, which would inflate the scan result and demand absurd
    # oversampling.
    n_scan = 500
    k_scan = np.linspace(0.0, min(k_cube_bare, float(psf.maxk)), n_scan)

    import galsim

    psf_ft = np.array(
        [abs(psf.kValue(galsim.PositionD(0.0, float(k)))) for k in k_scan]
    )

    above = k_scan[psf_ft > threshold]
    if len(above) == 0:
        # FT[PSF](k=0) is ~1 for a flux-normalized PSF, so it must exceed
        # threshold; an empty result means the PSF is not normalized (a real
        # bug). Returning 0 would silently undersize the grism fine-grid and
        # alias the render -- raise loudly instead.
        raise ValueError(
            f"grism effective-maxk scan found no k with FT[PSF] > threshold "
            f"({threshold:g}); FT[PSF](0)={psf_ft[0]:g} (expected ~1 for a "
            f"flux-normalized PSF). The supplied PSF is likely not normalized."
        )
    return float(above[-1])


def _oversample_from_maxk(effective_maxk: float, pixel_scale: float) -> int:
    """Derive oversample factor from effective maxk and pixel scale.

    Returns the smallest odd integer oversample such that the effective
    Nyquist frequency ``oversample × π / pixel_scale`` exceeds maxk.
    """
    k_nyquist = np.pi / pixel_scale
    if effective_maxk <= k_nyquist:
        return 1
    oversample = int(np.ceil(effective_maxk / k_nyquist))
    if oversample % 2 == 0:
        oversample += 1
    return oversample


def _extract_worst_case_params(model, priors) -> tuple:
    """Extract worst-case params from priors for maxk and stepk.

    For maxk: smallest scale length × smallest cosi (most compact,
    most inclined → highest maxk).
    For stepk: largest scale length (most extended → smallest stepk).

    Returns
    -------
    worst_maxk_params : dict
    worst_stepk_params : dict
    """
    param_names = model.PARAMETER_NAMES
    worst_maxk_params = {}
    worst_stepk_params = {}

    for name in param_names:
        spec = priors._param_spec.get(name)
        if spec is None:
            continue

        # fixed scalar
        if isinstance(spec, (int, float)):
            worst_maxk_params[name] = float(spec)
            worst_stepk_params[name] = float(spec)
            continue

        prior = spec
        # scale-length params may carry a composite component prefix
        # (disk_rscale, bulge_hlr); the 'h_over' guard excludes the
        # thickness ratios h_over_r / bulge_h_over_hlr, which are not scales
        bare = name.rsplit('_', 1)[-1]
        is_scale = bare in ('rscale', 'hlr') and 'h_over' not in name
        from kl_pipe.priors import LogNormal

        if is_scale and isinstance(prior, LogNormal):
            # unbounded LogNormal scale prior (e.g. the bulge-disk size-relation
            # bulge_hlr): use k-sigma effective bounds -- smallest size -> highest
            # maxk, largest -> smallest stepk. Wider bounds only enlarge the grid,
            # never shrink it, so a conservative k is safe against aliasing.
            k_sigma = 4.0
            worst_maxk_params[name] = float(
                prior.median * np.exp(-k_sigma * prior.sigma)
            )
            worst_stepk_params[name] = float(
                prior.median * np.exp(k_sigma * prior.sigma)
            )
            continue
        if hasattr(prior, 'low') and hasattr(prior, 'high'):
            if is_scale:
                # smallest scale → highest maxk (also the velocity-gradient
                # worst case: smallest rscale → steepest gradient → highest k_G)
                worst_maxk_params[name] = prior.low
                worst_stepk_params[name] = prior.high
            elif name == 'cosi':
                # smallest cosi (most edge-on) → highest maxk for intensity
                # AND highest sin(i) for velocity-gradient bandwidth
                worst_maxk_params[name] = prior.low
                worst_stepk_params[name] = prior.low
            elif name == 'n_sersic':
                # highest n → slowest FT decay → highest maxk
                worst_maxk_params[name] = prior.high
                worst_stepk_params[name] = prior.high
            elif name == 'nu':
                # most negative nu → slowest FT decay → highest maxk
                worst_maxk_params[name] = prior.low
                worst_stepk_params[name] = prior.low
            elif name == 'vcirc':
                # largest vcirc → steepest velocity gradient → highest k_G
                worst_maxk_params[name] = prior.high
                worst_stepk_params[name] = prior.high
            else:
                mid = 0.5 * (prior.low + prior.high)
                worst_maxk_params[name] = mid
                worst_stepk_params[name] = mid
        else:
            # non-uniform prior: use mean if available
            if hasattr(prior, 'mean'):
                worst_maxk_params[name] = prior.mean
                worst_stepk_params[name] = prior.mean

    return worst_maxk_params, worst_stepk_params


# ============================================================================
# Top-level builders for obs-aware RenderConfig sizing
# ============================================================================
#
# The classmethods ``RenderConfig.for_priors`` / ``RenderConfig.for_grism_priors``
# are the underlying primitives; they operate on a flat ``model.PARAMETER_NAMES``
# namespace and bare priors. The builders below are the user-facing entry points
# for the SourceModel API: they accept dotted-key ``PriorDict`` and the same
# primitives the ``build_*_obs`` factories take (image_pars / grism_pars, psf,
# pixel_response, broadband_key), so users construct an rc and an obs with the
# same arguments and thread the rc into the obs.
#
#   rc  = build_image_render_config(source, priors, image_pars, broadband_key='F087', psf=psf)
#   obs = build_image_obs(image_pars, psf=psf, broadband_key='F087', render_config=rc, data=..., variance=...)
#
# Skipping the builder yields ``build_image_obs``'s safe-default rc
# (``RenderConfig()`` -- point-sampled, oversample=1); appropriate for tutorials
# and quick renders, but undersized for inference with tight priors.


def build_image_render_config(
    source: 'SourceModel',
    priors: 'PriorDict',
    image_pars: 'ImagePars',
    broadband_key: str,
    *,
    psf=None,
    pixel_response: 'PixelResponse' = None,
    folding_threshold: float = 5e-3,
    maxk_threshold: float = 1e-3,
) -> RenderConfig:
    """Worst-case ``RenderConfig`` for an ``ImageObs`` channel.

    Looks up ``source.broadband_models[broadband_key]``, extracts the
    band-specific subset of the dotted-key ``priors`` (resolution
    ``<broadband_key>.<bare>`` → ``<bare>`` → verbatim), runs model-specific
    prior safety (e.g. Spergel cusp regime), and delegates to
    ``RenderConfig.for_priors``.

    Parameters
    ----------
    source : SourceModel
        Must have ``broadband_key`` in ``source.broadband_models``.
    priors : PriorDict
        Dotted-key SourceModel priors.
    image_pars : ImagePars
        Coarse pixel grid; ``pixel_scale`` is read from here.
    broadband_key : str
        Band name to size the rc for. Must exist in
        ``source.broadband_models``.
    psf : galsim.GSObject, optional
        PSF for the worst-case maxk product walk; matches what gets
        passed to ``build_image_obs``.
    pixel_response : PixelResponse, optional
        Defaults to ``BoxPixel(image_pars.pixel_scale)`` to match
        ``build_image_obs``'s default. Pass ``None`` to skip pixel
        damping in the worst-case scan (rarely what you want for
        inference).
    folding_threshold, maxk_threshold : float
        Passed through to ``RenderConfig.for_priors``.

    Returns
    -------
    RenderConfig
        Sized for the worst-case maxk and stepk in the prior bounds.

    Raises
    ------
    ValueError
        If ``broadband_key`` is not in ``source.broadband_models``.
    """
    from kl_pipe.pixel import BoxPixel
    from kl_pipe.source import _component_priors_for_intensity

    if broadband_key not in source.broadband_models:
        raise ValueError(
            f"broadband_key '{broadband_key}' not in source.broadband_models "
            f"(have: {sorted(source.broadband_models)})"
        )

    model = source.broadband_models[broadband_key]
    sub_priors = _component_priors_for_intensity(
        priors, broadband_key, model.PARAMETER_NAMES
    )

    # model-specific prior validation (loud failure before the worst-case scan)
    if hasattr(model, 'check_priors_safe'):
        model.check_priors_safe(sub_priors)

    if pixel_response is None:
        pixel_response = BoxPixel(image_pars.pixel_scale)

    return RenderConfig.for_priors(
        model,
        sub_priors,
        image_pars.pixel_scale,
        pixel_response=pixel_response,
        psf=psf,
        folding_threshold=folding_threshold,
        maxk_threshold=maxk_threshold,
    )


def build_grism_render_config(
    source: 'SourceModel',
    priors: 'PriorDict',
    grism_pars: 'GrismPars',
    *,
    psf=None,
    folding_threshold: float = 5e-3,
    maxk_threshold: float = 1e-3,
    min_oversample: int = 5,
) -> RenderConfig:
    """Worst-case ``RenderConfig`` for a ``GrismObs`` cube.

    Iterates ``source.emission_lines``; for each line that owns a spatial
    profile (lines borrowing via ``intensity_key`` are validated through
    their owner), computes the per-line cube-slice rc via
    ``RenderConfig.for_grism_priors`` (Minkowski-sum bandwidth bound,
    intensity-FT support ⊕ velocity-modulation Gaussian support, damped
    by PSF). Returns the line with the largest required oversample
    (single shared spatial grid -> the most demanding line dictates).

    Math: see ``docs/notes/grism_cube_bandwidth.tex``.

    Parameters
    ----------
    source : SourceModel
        Must have ``velocity_model`` set and ``emission_lines`` non-empty.
    priors : PriorDict
        Dotted-key SourceModel priors. Required keys:
        ``<line>.<int_param>`` for each spatial-owner line,
        ``vel.<vel_param>`` for the velocity model,
        ``<disp_owner>.dispersion`` for each line's sigma_v (``disp_owner``
        is ``line.dispersion_key`` if set else the line key itself),
        plus shared ``cosi``, ``theta_int``, ``g1``, ``g2``.
    grism_pars : GrismPars
        Coarse pixel scale is read from ``grism_pars.image_pars.pixel_scale``.
    psf : galsim.GSObject, optional
        Per-slice PSF; passed through to
        ``compute_effective_maxk_grism``.
    folding_threshold, maxk_threshold : float
        Passed through to ``RenderConfig.for_grism_priors``.
    min_oversample : int
        Accuracy floor on the derived oversample (default 5); see
        ``RenderConfig.for_grism_priors``.

    Returns
    -------
    RenderConfig
        Worst-case across spatial-owner emission lines.

    Raises
    ------
    ValueError
        If ``source.velocity_model`` is None or ``source.emission_lines``
        is empty or no line owns a spatial profile.
    KeyError
        If a required ``<line>.dispersion`` prior key is missing.
    """
    from kl_pipe.source import _component_priors_for_intensity

    if source.velocity_model is None:
        raise ValueError(
            "build_grism_render_config requires source.velocity_model to be set"
        )
    if not source.emission_lines:
        raise ValueError(
            "build_grism_render_config requires non-empty source.emission_lines"
        )

    coarse_pixel_scale = grism_pars.image_pars.pixel_scale
    velocity_priors = _component_priors_for_intensity(
        priors, 'vel', source.velocity_model.PARAMETER_NAMES
    )

    worst_rc = None
    for line_key, line in source.emission_lines.items():
        if line.intensity is None:
            # spatial profile borrowed via intensity_key; validated via owner
            continue
        intensity_model = line.intensity
        intensity_priors = _component_priors_for_intensity(
            priors, line_key, intensity_model.PARAMETER_NAMES
        )

        # model-specific prior safety (e.g. Spergel cusp regime)
        if hasattr(intensity_model, 'check_priors_safe'):
            intensity_model.check_priors_safe(intensity_priors)

        # sigma_v lookup: per-line dispersion (or shared via dispersion_key)
        disp_owner = (
            line.dispersion_key if line.dispersion_key is not None else line_key
        )
        disp_key = f'{disp_owner}.dispersion'
        if disp_key not in priors._param_spec:
            raise KeyError(
                f"emission line '{line_key}' requires prior key '{disp_key}'; "
                f"available: {sorted(priors._param_spec)}"
            )
        spec = priors._param_spec[disp_key]
        if hasattr(spec, 'low'):
            sigma_v_min = float(spec.low)
        else:
            sigma_v_min = float(spec)

        rc = RenderConfig.for_grism_priors(
            intensity_model=intensity_model,
            velocity_model=source.velocity_model,
            intensity_priors=intensity_priors,
            velocity_priors=velocity_priors,
            sigma_v_min=sigma_v_min,
            coarse_pixel_scale=coarse_pixel_scale,
            psf=psf,
            folding_threshold=folding_threshold,
            maxk_threshold=maxk_threshold,
            min_oversample=min_oversample,
        )
        if worst_rc is None or rc.oversample > worst_rc.oversample:
            worst_rc = rc

    if worst_rc is None:
        raise ValueError(
            "no emission line owns a spatial profile (all use intensity_key); "
            "cannot derive grism RenderConfig"
        )
    return worst_rc


def _unbounded_tail_upper(spec, n_sd_unbounded: float) -> float:
    """n-sigma upper tail of an unbounded-above prior, in LINEAR units.

    Gaussian mu/sigma are linear-space; LogNormal mu/sigma are log-space and
    must be exponentiated. Unknown unbounded types raise rather than guess:
    a generic mu + n*sigma silently returns log-space values for log-space
    priors.
    """
    from kl_pipe.priors import Gaussian, LogNormal

    if isinstance(spec, LogNormal):
        return float(np.exp(float(spec.mu) + n_sd_unbounded * float(spec.sigma)))
    if isinstance(spec, Gaussian):
        return float(spec.mu) + n_sd_unbounded * float(spec.sigma)
    raise TypeError(
        f"cannot bound unbounded prior type {type(spec).__name__}; add an "
        "explicit tail rule to _unbounded_tail_upper"
    )


def _prior_upper(spec, n_sd_unbounded: float) -> float:
    """Worst-case upper value of a prior spec (or a fixed numeric)."""
    if not hasattr(spec, 'bounds'):
        return float(spec)
    _, high = spec.bounds
    if high is not None:
        return float(high)
    # covers all but erfc-negligible prior mass
    return _unbounded_tail_upper(spec, n_sd_unbounded)


def _prior_lower(spec, n_sd_unbounded: float) -> float:
    """Worst-case lower value of a prior spec (or a fixed numeric)."""
    if not hasattr(spec, 'bounds'):
        return float(spec)
    low, _ = spec.bounds
    if low is not None:
        return float(low)
    from kl_pipe.priors import Gaussian

    if isinstance(spec, Gaussian):
        return float(spec.mu) - n_sd_unbounded * float(spec.sigma)
    raise TypeError(f"cannot bound unbounded-below prior type {type(spec).__name__}")


def _prior_abs_max(spec, n_sd_unbounded: float) -> float:
    """Worst-case |value| of a prior spec (or a fixed numeric)."""
    if not hasattr(spec, 'bounds'):
        return abs(float(spec))
    low, high = spec.bounds
    if low is not None and high is not None:
        return max(abs(float(low)), abs(float(high)))
    upper = _unbounded_tail_upper(spec, n_sd_unbounded)
    if low is None:
        # unbounded below too (Gaussian): the lower tail can dominate |value|
        from kl_pipe.priors import Gaussian

        if isinstance(spec, Gaussian):
            lower = float(spec.mu) - n_sd_unbounded * float(spec.sigma)
            return max(abs(lower), abs(upper))
        raise TypeError(
            f"cannot bound unbounded-below prior type {type(spec).__name__}"
        )
    # bounded below (e.g. LogNormal at 0): |value| peaks at the upper tail
    return max(abs(float(low)), abs(upper))


def line_window_halfwidth_for_priors(
    source: 'SourceModel',
    priors: 'PriorDict',
    grism_pars: 'GrismPars',
    oversample: int,
    *,
    n_sigma: float = 4.0,
    n_sd_unbounded: float = 6.0,
    line_kernel: str = 'keys6',
) -> int:
    """Prior-safe ``line_window_halfwidth`` for the analytic dispersal path.

    The analytic line deposit spreads each spaxel's flux over a static
    window of ``+/- halfwidth`` fine pixels around the source column. The
    window must cover, for every parameter draw the sampler can visit,
    the deposit-center offset plus the profile width:

        |xi| <= |lambda_line - lambda_ref| / D * os
                + lambda_line * v_max / c / D * os
        n_sigma * sigma_s <= n_sigma * lambda_line * sigma_v_max / c / D * os

    with D the dispersion (nm per coarse pixel) and os the spatial
    oversample. Worst case over emission lines; ``v_max`` is bounded by
    ``|vel.v0| + vel.vcirc`` at the prior extremes (any LOS-projected
    rotation curve satisfies ``|v_los| <= |v0| + vcirc``). Truncating at
    ``n_sigma = 4`` leaves erfc(4/sqrt(2)) ~ 6e-5 of the line flux, below
    the external-reference floors; ``line_kernel_support + 1`` extra pixels
    cover the interpolation-kernel support and rounding.

    Unbounded (Gaussian) priors use ``mu +/- n_sd_unbounded * sigma``.

    Raises ``KeyError`` if ``vel.v0``, ``vel.vcirc``, ``z``, or a line's
    ``<disp_owner>.dispersion`` entry is missing from ``priors``.
    """
    from kl_pipe.constants import C_KMS
    from kl_pipe.dispersion import line_kernel_support

    spec = priors._param_spec
    for required in ('vel.v0', 'vel.vcirc', 'z'):
        if required not in spec:
            raise KeyError(
                f"line_window_halfwidth_for_priors requires prior key "
                f"'{required}'; available: {sorted(spec)}"
            )
    v_max = _prior_abs_max(spec['vel.v0'], n_sd_unbounded) + _prior_upper(
        spec['vel.vcirc'], n_sd_unbounded
    )
    z_max = _prior_upper(spec['z'], n_sd_unbounded)
    z_min = _prior_lower(spec['z'], n_sd_unbounded)

    if not source.emission_lines:
        raise ValueError(
            "line_window_halfwidth_for_priors requires non-empty "
            "source.emission_lines"
        )
    scale = oversample / grism_pars.dispersion  # fine px per nm
    worst = 0.0
    for line_key, line in source.emission_lines.items():
        disp_owner = (
            line.dispersion_key if line.dispersion_key is not None else line_key
        )
        disp_key = f'{disp_owner}.dispersion'
        if disp_key not in spec:
            raise KeyError(
                f"emission line '{line_key}' requires prior key '{disp_key}'; "
                f"available: {sorted(spec)}"
            )
        sigma_v_max = _prior_upper(spec[disp_key], n_sd_unbounded)
        lam_line = line.lambda_rest * (1.0 + z_max)
        # |lambda_line(z) - lambda_ref| is linear in z: worst at a z-prior endpoint
        offset_px = (
            max(
                abs(line.lambda_rest * (1.0 + z) - grism_pars.lambda_ref)
                for z in (z_min, z_max)
            )
            * scale
        )
        vel_px = lam_line * v_max / C_KMS * scale
        width_px = n_sigma * lam_line * sigma_v_max / C_KMS * scale
        worst = max(worst, offset_px + vel_px + width_px)
    return int(np.ceil(worst)) + line_kernel_support(line_kernel) + 1


def local_line_window_halfwidth_for_priors(
    source: 'SourceModel',
    priors: 'PriorDict',
    grism_pars: 'GrismPars',
    oversample: int,
    *,
    n_sigma: float = 6.0,
    n_sd_unbounded: float = 6.0,
    line_kernel: str = 'keys6',
) -> int:
    """Prior-safe ``line_window_halfwidth`` for ``line_window_mode='local'``.

    The local window is centred on each spaxel's own footprint centre, so it
    only has to cover the profile width:
    ``ceil(n_sigma * max sigma_s) + line_kernel_support + 1``
    with ``sigma_s = lambda_line * sigma_v_max / c / D * os`` at the prior
    extremes (worst case over emission lines, redshift at its prior upper
    bound). Beyond six sigma the line profile is below 1e-9 of its
    peak; the extra taps cover the kernel support and the centre rounding.
    Raises ``KeyError`` if ``z`` or a line's ``<disp_owner>.dispersion``
    prior is missing.
    """
    from kl_pipe.constants import C_KMS
    from kl_pipe.dispersion import line_kernel_support

    spec = priors._param_spec
    if 'z' not in spec:
        raise KeyError(
            "local_line_window_halfwidth_for_priors requires prior key 'z'; "
            f"available: {sorted(spec)}"
        )
    if not source.emission_lines:
        raise ValueError(
            "local_line_window_halfwidth_for_priors requires non-empty "
            "source.emission_lines"
        )
    z_max = _prior_upper(spec['z'], n_sd_unbounded)
    scale = oversample / grism_pars.dispersion  # fine px per nm
    sigma_s_max = 0.0
    for line_key, line in source.emission_lines.items():
        disp_owner = (
            line.dispersion_key if line.dispersion_key is not None else line_key
        )
        disp_key = f'{disp_owner}.dispersion'
        if disp_key not in spec:
            raise KeyError(
                f"emission line '{line_key}' requires prior key '{disp_key}'; "
                f"available: {sorted(spec)}"
            )
        sigma_v_max = _prior_upper(spec[disp_key], n_sd_unbounded)
        lam_line = line.lambda_rest * (1.0 + z_max)
        sigma_s_max = max(sigma_s_max, lam_line * sigma_v_max / C_KMS * scale)
    return int(np.ceil(n_sigma * sigma_s_max)) + line_kernel_support(line_kernel) + 1
