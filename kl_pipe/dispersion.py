"""
Grism dispersion: project 3D datacube onto 2D dispersed image.

Sub-pixel shifts use pull semantics with a keys6 (default) or bilinear
interpolant; the closed-form analytic line deposit uses the same kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from kl_pipe.spectral import CubePars

from kl_pipe.parameters import ImagePars
from kl_pipe.constants import C_KMS


@dataclass(frozen=True)
class GrismPars:
    """Defines grism observation parameters for dispersing a datacube.

    ``dispersion_angle_detector`` is in the detector pixel frame (the
    direction the grism disperses light across detector pixels). For
    Roman G150 / P127 the value is 0 (dispersion along detector +x).
    Per-observation variation in the *celestial* dispersion direction
    arises from the obs's WCS rotation, not this field.

    ``dispersion_angle`` is a backward-compat alias accepted as a kwarg
    on construction (and exposed as a read-only attribute) so existing
    callsites keep working. New code should use ``dispersion_angle_detector``.

    ``throughput`` is optional; None = flat 100% (OK for narrow windows).
    """

    image_pars: ImagePars  # spatial grid of source cutout
    dispersion: float  # nm/pixel (~1.1 for Roman)
    lambda_ref: float  # reference wavelength nm (zero-offset point)
    # exactly one of dispersion_angle_detector / dispersion_angle must be set
    dispersion_angle_detector: Optional[float] = None  # radians, detector frame
    dispersion_angle: Optional[float] = None  # legacy alias (deprecated)
    throughput: Optional[jnp.ndarray] = None  # T(lambda), shape (Nlambda,)

    def __post_init__(self):
        if self.dispersion <= 0:
            raise ValueError(f"dispersion must be > 0, got {self.dispersion}")
        # resolve dispersion_angle / dispersion_angle_detector alias
        det = self.dispersion_angle_detector
        legacy = self.dispersion_angle
        if det is None and legacy is None:
            raise ValueError(
                "GrismPars requires dispersion_angle_detector (or legacy "
                "dispersion_angle) to be set"
            )
        if det is not None and legacy is not None and det != legacy:
            raise ValueError(
                f"GrismPars: dispersion_angle_detector ({det}) and legacy "
                f"dispersion_angle ({legacy}) disagree; pass only one"
            )
        canonical = det if det is not None else legacy
        # frozen dataclass — use object.__setattr__ to populate both fields
        # so reads of either name return the canonical value
        if det is None:
            object.__setattr__(self, 'dispersion_angle_detector', canonical)
        if legacy is None:
            object.__setattr__(self, 'dispersion_angle', canonical)

    def to_cube_pars(
        self,
        z: float,
        velocity_window_kms: float = 3000.0,
        n_lambda: int = None,
        line_lambdas_rest: tuple = None,
        slice_width_kms: float = None,
    ) -> 'CubePars':
        """Build CubePars centered on the emission line complex at redshift z.

        Parameters
        ----------
        z : float
            Galaxy redshift.
        velocity_window_kms : float
            Half-width of velocity window in km/s. Default 3000.
        n_lambda : int, optional
            Number of wavelength pixels. If None (and ``slice_width_kms``
            is None), sized so slices are ~1 dispersion pixel apart --
            fine for exploration, too coarse for production fits (see
            ``build_grism_obs``).
        line_lambdas_rest : tuple of float, optional
            Rest-frame wavelengths (nm) of lines to cover. If None, uses
            H-alpha (``LINE_LAMBDAS['Halpha']``, vacuum).
        slice_width_kms : float, optional
            Wavelength slice width in velocity units (km/s). Mutually
            exclusive with ``n_lambda``; see ``build_grism_obs`` for the
            sizing rule.
        """
        from kl_pipe.spectral import CubePars

        if line_lambdas_rest is None:
            from kl_pipe.lines import LINE_LAMBDAS

            line_lambdas_rest = (LINE_LAMBDAS['Halpha'],)

        # observed wavelength range covering all lines + velocity window
        lam_obs = [(lam * (1.0 + z)) for lam in line_lambdas_rest]
        lam_min_line = min(lam_obs)
        lam_max_line = max(lam_obs)

        # velocity window in wavelength units
        lam_center = 0.5 * (lam_min_line + lam_max_line)
        dlam_vel = lam_center * velocity_window_kms / C_KMS

        lam_min = lam_min_line - dlam_vel
        lam_max = lam_max_line + dlam_vel

        if slice_width_kms is not None:
            if n_lambda is not None:
                raise ValueError(
                    "pass either n_lambda or slice_width_kms, not both "
                    f"(got n_lambda={n_lambda}, slice_width_kms={slice_width_kms})"
                )
            if slice_width_kms <= 0:
                raise ValueError(f"slice_width_kms must be > 0, got {slice_width_kms}")
            dlam_slice = lam_center * slice_width_kms / C_KMS
            n_lambda = int(np.ceil((lam_max - lam_min) / dlam_slice)) + 1
            n_lambda = max(n_lambda, 3)

        if n_lambda is None:
            n_lambda = int(np.ceil((lam_max - lam_min) / self.dispersion)) + 1
            n_lambda = max(n_lambda, 3)

        lambda_grid = jnp.linspace(lam_min, lam_max, n_lambda)
        return CubePars(image_pars=self.image_pars, lambda_grid=lambda_grid)

    @property
    def output_shape(self) -> Tuple[int, int]:
        """Output shape = same as input spatial grid (source cutout)."""
        return (self.image_pars.Nrow, self.image_pars.Ncol)


def _map_coordinates_keys6(img: jnp.ndarray, coords: jnp.ndarray) -> jnp.ndarray:
    """Separable keys6 interpolation of ``img`` at ``coords`` (2, ...), zero outside.

    The keys6 analogue of ``map_coordinates(order=1, mode='constant')``:
    6 x 6 taps around each sample point, weights ``keys6_kernel`` of the
    offsets (exact at integer coordinates, reproduces cubics).
    """
    nrow, ncol = img.shape
    offs = jnp.arange(-2, 4)

    def axis_taps(c):
        base = jnp.floor(c)
        taps = base[..., None] + offs
        return taps.astype(jnp.int32), keys6_kernel(c[..., None] - taps)

    rt, rw = axis_taps(coords[0])
    ct, cw = axis_taps(coords[1])
    rv = (rt >= 0) & (rt < nrow)
    cv = (ct >= 0) & (ct < ncol)
    vals = img[
        jnp.clip(rt, 0, nrow - 1)[..., :, None], jnp.clip(ct, 0, ncol - 1)[..., None, :]
    ]
    vals = jnp.where(rv[..., :, None] & cv[..., None, :], vals, 0.0)
    return jnp.einsum('...ij,...i,...j->...', vals, rw, cw)


def disperse_cube(
    cube: jnp.ndarray,
    grism_pars: GrismPars,
    lambda_grid: jnp.ndarray,
    oversample: int = 1,
    image_rotation: float = 0.0,
    line_kernel: str = 'keys6',
) -> jnp.ndarray:
    """Project 3D datacube onto 2D dispersed grism image.

    Uses pull semantics: sampling at [Y - dy, X - dx] shifts content by
    (+dy, +dx). Each slice is resampled with the ``line_kernel``
    interpolant: keys6 (default; separable 6-point cubic convolution, no
    added blur) or tent (bilinear, ``map_coordinates(order=1)``). Fully
    differentiable.

    When ``image_rotation`` is nonzero, the input cube is interpreted as
    celestial-frame (built with ``image_rotation=0``) and the roll rotation
    is fused into the sampling coordinates: each slice is sampled at
    ``R(-phi) . (q - s_k - c) + c`` (Cartesian components; ``c`` = stamp
    center, ``s_k`` = detector-frame dispersion shift), so the output is
    the detector-frame dispersed image with dispersion along the detector
    axis set by ``dispersion_angle_detector``. This is an exact change of
    variables from rotating model parameters into the detector frame before
    cube assembly; only the interpolation error differs (rotated
    sample coordinates are fractional in both axes). Costs zero extra
    interpolation passes. Sign convention matches
    ``coordinates.rotate_position`` (celestial-to-detector).

    The input cube may be at fine spatial resolution (post-PSF,
    pre-pixel-response). When ``oversample > 1``, the cube spatial shape
    is ``(Nrow * oversample, Ncol * oversample, Nlambda)`` and
    ``grism_pars.dispersion`` is in nm per coarse detector pixel; the
    function rescales pixel offsets by ``oversample`` so the
    wavelength-driven shift indexes correctly into the fine grid. The
    output spatial shape matches the input cube's spatial shape (fine
    if ``oversample > 1``); the caller is responsible for applying the
    BoxPixel sinc + coarse-pixel-center readout at the 2D output
    (``kl_pipe.grism._apply_post_dispersion_pixel_response``).

    Parameters
    ----------
    cube : jnp.ndarray
        PSF-convolved datacube, shape ``(Nrow, Ncol, Nlambda)`` or
        ``(Nrow * oversample, Ncol * oversample, Nlambda)`` when
        ``oversample > 1``.
    grism_pars : GrismPars
        Grism parameters. ``dispersion`` is in nm/coarse-pixel.
    lambda_grid : jnp.ndarray
        Wavelength array nm, shape (Nlambda,).
    oversample : int, default 1
        Spatial oversampling factor of the input cube relative to
        ``grism_pars.image_pars``. Pixel offsets are scaled by this
        factor so wavelength shifts map correctly into the fine grid.
    image_rotation : float, default 0.0
        Celestial-to-detector rotation (radians) fused into the sampling
        coordinates (shared-cube pathway). ``0.0`` reproduces the classic
        detector-frame dispersion exactly. Must be a static Python float
        (read from frozen obs aux), not a traced value.
    line_kernel : str, default 'keys6'
        Slice resampling kernel, ``'keys6'`` or ``'tent'`` (bilinear). With
        the analytic path on the same kernel, the analytic deposit is the
        n_lambda -> infinity limit of this shift-and-add.

    Returns
    -------
    jnp.ndarray
        Dispersed 2D image, shape matches the spatial dimensions of
        ``cube`` (fine when ``oversample > 1``).
    """
    line_kernel_support(line_kernel)  # validates the name
    Nrow, Ncol, Nlam = cube.shape
    angle = grism_pars.dispersion_angle_detector

    # pixel offsets for each wavelength slice relative to reference. The
    # dispersion is in nm per *coarse* detector pixel; if the input cube
    # is at fine resolution (oversample > 1), scale offsets up to fine
    # pixels so the shift indexes the fine grid correctly.
    pixel_offsets = (
        (lambda_grid - grism_pars.lambda_ref) / grism_pars.dispersion * oversample
    )

    cos_a = jnp.cos(angle)
    sin_a = jnp.sin(angle)

    # base pixel coordinates (default float dtype: float64 under x64,
    # float32 under KLPIPE_FP32 -- avoids downcast warnings in fp32 mode)
    rows = jnp.arange(Nrow, dtype=float)
    cols = jnp.arange(Ncol, dtype=float)
    Y_base, X_base = jnp.meshgrid(rows, cols, indexing='ij')

    # throughput
    throughput = grism_pars.throughput
    if throughput is None:
        throughput = jnp.ones(Nlam)

    # delta_lambda for integration (nm per wavelength pixel). A single-slice
    # cube carries no spectral information to disperse; refuse loudly rather
    # than silently integrating with an arbitrary dlam=1 nm.
    if Nlam < 2:
        raise ValueError(
            f"disperse_cube requires Nlam >= 2 (got Nlam={Nlam}); a "
            f"single-wavelength cube has no spectral axis to disperse."
        )
    dlam = jnp.abs(lambda_grid[1] - lambda_grid[0])

    # trapezoid endpoint weights: the boundary slices are the edges of the
    # integration window, not interior samples, so they contribute half a
    # dlam each. This removes the rectangle-rule flux excess on the smooth
    # continuum; the emission-line term is unaffected (integrated exactly
    # per bin and zero at the window edges).
    quad_weight = jnp.ones(Nlam).at[0].set(0.5).at[-1].set(0.5)

    # accumulate dispersed image. The sequential per-slice loop is intentional:
    # restructuring it as vmap/scan (same algorithm) cut compile ~10x but
    # regressed runtime ~2.5x on CPU (benchmarked), and inference is
    # runtime-dominated. This is a CPU result for same-algorithm variants; a
    # precomputed fixed-dispersion operator and GPU execution are untested and
    # could differ.
    dispersed = jnp.zeros((Nrow, Ncol))

    # rotation center: stamp center in pixel indices, matching the
    # centered-grid convention of build_map_grid_from_image_pars
    # (x = cols, y = rows, center at (N - 1) / 2)
    c_row = (Nrow - 1) / 2.0
    c_col = (Ncol - 1) / 2.0
    cos_r = jnp.cos(image_rotation)
    sin_r = jnp.sin(image_rotation)

    for k in range(Nlam):
        offset_k = pixel_offsets[k]
        dx_k = offset_k * cos_a  # shift along x (cols)
        dy_k = offset_k * sin_a  # shift along y (rows)

        if image_rotation == 0.0:
            # pull semantics: sample source at (Y - dy, X - dx)
            coords = jnp.array([Y_base - dy_k, X_base - dx_k])
        else:
            # shared-cube pathway: rotate the pull coordinates about the
            # stamp center into the celestial frame, x_cel = R(-phi) x_det
            u = X_base - dx_k - c_col
            v = Y_base - dy_k - c_row
            coords = jnp.array(
                [
                    c_row + sin_r * u + cos_r * v,
                    c_col + cos_r * u - sin_r * v,
                ]
            )

        if line_kernel == 'keys6':
            shifted = _map_coordinates_keys6(cube[:, :, k], coords)
        else:
            shifted = jax.scipy.ndimage.map_coordinates(
                cube[:, :, k], coords, order=1, mode='constant', cval=0.0
            )

        dispersed = dispersed + shifted * throughput[k] * dlam * quad_weight[k]

    return dispersed


def build_grism_pars_for_line(
    lambda_rest: float,
    redshift: float,
    image_pars: ImagePars = None,
    pixel_scale: float = 0.11,
    Nrow: int = 32,
    Ncol: int = 32,
    dispersion: float = 1.1,
    dispersion_angle: float = 0.0,
) -> GrismPars:
    """Convenience factory for Roman grism centered on a specific line."""
    if image_pars is None:
        image_pars = ImagePars(
            shape=(Nrow, Ncol), pixel_scale=pixel_scale, indexing='ij'
        )
    lambda_ref = lambda_rest * (1.0 + redshift)
    return GrismPars(
        image_pars=image_pars,
        dispersion=dispersion,
        lambda_ref=lambda_ref,
        dispersion_angle=dispersion_angle,
    )


# need jax import for map_coordinates
import jax


# ============================================================================
# Precomputed dispersion operator (shared-cube pathway)
# ============================================================================
#
# Dispersion + roll rotation + interpolation form a FIXED linear map on the
# cube: the sampling coordinates depend only on static geometry (grism pars,
# wavelength grid, oversample, relative roll rotation), never on model
# parameters. Materializing that map as one sparse matrix per roll replaces
# the per-slice interpolation loop with a single matvec whose backward pass
# is the exact transpose. Measured (2026-07-04, M3 Max fp64, 32x32/os=3/
# Nlam=25, 4 rolls): 2.9x faster gradient than the per-roll path, vs 1.2x
# for the fused bilinear loop; bit-identical to running the interpolation
# directly.
#
# Interpolation is Catmull-Rom cubic (Keys a=-0.5). Bilinear sub-pixel
# smoothing at rotated sample coordinates biases inclination-like posterior
# modes at the 0.35-sigma level in tight-posterior tests; cubic measures at
# the per-roll accuracy floor (Fisher-projected shift 0.005 sigma, MCMC
# -0.006 sigma). Grid padding and mean-transfer-function deconvolution were
# measured and rejected as alternatives (the former does not touch the
# posterior-relevant mode; the latter overcorrects ~2x).


def _catmull_rom_weights(f: np.ndarray) -> np.ndarray:
    """Keys cubic-convolution weights (a=-0.5) for taps at offsets
    (-1, 0, +1, +2) around the floor of the sample coordinate.

    ``f`` is the fractional part in [0, 1). Weights sum to 1 exactly for
    any f (partition of unity), so flux normalization is preserved.
    """
    a = -0.5
    t0, t1, t2, t3 = 1.0 + f, f, 1.0 - f, 2.0 - f
    return np.stack(
        [
            a * t0**3 - 5 * a * t0**2 + 8 * a * t0 - 4 * a,
            (a + 2) * t1**3 - (a + 3) * t1**2 + 1.0,
            (a + 2) * t2**3 - (a + 3) * t2**2 + 1.0,
            a * t3**3 - 5 * a * t3**2 + 8 * a * t3 - 4 * a,
        ]
    )


def precompute_dispersion_operator(
    grism_pars: GrismPars,
    lambda_grid,
    oversample: int = 1,
    image_rotation: float = 0.0,
    interp: str = 'cubic',
):
    """Build the sparse linear operator mapping a (possibly rotated) cube
    to the detector-frame dispersed image.

    The operator ``L`` satisfies
    ``dispersed.ravel() = L @ jnp.transpose(cube, (2, 0, 1)).ravel()``
    (wavelength-major cube flattening); apply via
    ``apply_dispersion_operator``. Rows are detector fine pixels; columns
    are (wavelength slice, cube fine pixel); entries are interpolation
    weights x throughput x dlam. Sample coordinates follow the same
    geometry as ``disperse_cube(image_rotation=...)``: pull semantics,
    rotation about the stamp center, cval=0 outside the cube (taps
    falling outside get weight zero).

    ``image_rotation`` here is the rotation between the frame the cube
    was BUILT in and this observation's detector frame (for a shared cube
    anchored at a reference roll: ``rot_obs - rot_anchor``).

    Construction is host-side numpy (static geometry) and is intended to
    run once per (roll, grid config) at task/likelihood construction; the
    operator is model- and galaxy-independent, so one operator serves
    every galaxy sharing the configuration.

    Parameters
    ----------
    grism_pars : GrismPars
        Dispersion parameters; ``dispersion`` in nm per COARSE pixel.
    lambda_grid : array
        Wavelength grid (nm), shape (Nlambda,).
    oversample : int
        Spatial oversampling of the cube grid relative to
        ``grism_pars.image_pars``.
    image_rotation : float
        Cube-frame-to-detector rotation (radians), fused into the sample
        coordinates. Static Python float.
    interp : str
        Interpolation kernel. Only ``'cubic'`` (Catmull-Rom) is
        supported: bilinear sub-pixel smoothing measurably biases
        inclination-like posterior modes (see module note).

    Returns
    -------
    jax.experimental.sparse.BCOO
        Shape ``(Nrow*Ncol, Nrow*Ncol*Nlambda)`` (fine pixels).
    """
    from jax.experimental import sparse as jsparse

    if interp != 'cubic':
        raise ValueError(
            f"precompute_dispersion_operator supports interp='cubic' only "
            f"(got {interp!r}); bilinear sub-pixel smoothing biases "
            f"inclination-like posterior modes (measured 0.35 sigma in "
            f"tight-posterior tests). Use disperse_cube for the loop path."
        )
    lambda_grid = np.asarray(lambda_grid)
    Nlam = lambda_grid.shape[0]
    if Nlam < 2:
        raise ValueError(
            f"precompute_dispersion_operator requires Nlam >= 2 (got {Nlam})"
        )
    Nrow = grism_pars.image_pars.Nrow * oversample
    Ncol = grism_pars.image_pars.Ncol * oversample

    pixel_offsets = (
        (lambda_grid - grism_pars.lambda_ref) / grism_pars.dispersion * oversample
    )
    angle = grism_pars.dispersion_angle_detector
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    throughput = grism_pars.throughput
    if throughput is None:
        throughput = np.ones(Nlam)
    else:
        throughput = np.asarray(throughput)
    dlam = float(abs(lambda_grid[1] - lambda_grid[0]))

    # trapezoid endpoint weights, matching disperse_cube (edge slices count
    # half a dlam); the two dispersal pathways must stay quadrature-identical
    quad_weight = np.ones(Nlam)
    quad_weight[0] = 0.5
    quad_weight[-1] = 0.5

    rows_grid, cols_grid = np.mgrid[0:Nrow, 0:Ncol].astype(np.float64)
    c_row, c_col = (Nrow - 1) / 2.0, (Ncol - 1) / 2.0
    cos_r, sin_r = np.cos(image_rotation), np.sin(image_rotation)

    npix = Nrow * Ncol
    out_rows, in_cols, weights = [], [], []
    row_index = np.arange(npix)
    for k in range(Nlam):
        dx_k = pixel_offsets[k] * cos_a
        dy_k = pixel_offsets[k] * sin_a
        # rotated pull coordinates about the stamp center (matches
        # disperse_cube's image_rotation branch)
        u = cols_grid - dx_k - c_col
        v = rows_grid - dy_k - c_row
        row_s = c_row + sin_r * u + cos_r * v
        col_s = c_col + cos_r * u - sin_r * v

        i0 = np.floor(row_s)
        j0 = np.floor(col_s)
        w_row = _catmull_rom_weights(row_s - i0)  # (4, Nrow, Ncol)
        w_col = _catmull_rom_weights(col_s - j0)
        scale = throughput[k] * dlam * quad_weight[k]
        for di in range(4):
            ii = i0.astype(np.int64) + (di - 1)
            valid_i = (ii >= 0) & (ii < Nrow)
            for dj in range(4):
                jj = j0.astype(np.int64) + (dj - 1)
                valid = valid_i & (jj >= 0) & (jj < Ncol)
                w = w_row[di] * w_col[dj] * scale
                w = np.where(valid, w, 0.0).ravel()
                keep = w != 0.0
                if not keep.any():
                    continue
                flat_in = (
                    k * npix
                    + np.clip(ii, 0, Nrow - 1) * Ncol
                    + np.clip(jj, 0, Ncol - 1)
                ).ravel()
                out_rows.append(row_index[keep])
                in_cols.append(flat_in[keep])
                weights.append(w[keep])

    data = jnp.asarray(np.concatenate(weights))
    coords = jnp.asarray(
        np.stack([np.concatenate(out_rows), np.concatenate(in_cols)], axis=1).astype(
            np.int32
        )
    )
    return jsparse.BCOO((data, coords), shape=(npix, npix * Nlam))


def apply_dispersion_operator(operator, cube: jnp.ndarray) -> jnp.ndarray:
    """Apply a precomputed dispersion operator to a cube.

    ``cube`` has shape (Nrow, Ncol, Nlambda) (fine pixels); returns the
    detector-frame dispersed image, shape (Nrow, Ncol). Linear in the
    cube with constant coefficients, so the autodiff backward pass is the
    exact operator transpose.
    """
    Nrow, Ncol, _ = cube.shape
    flat = jnp.transpose(cube, (2, 0, 1)).ravel()
    return (operator @ flat).reshape(Nrow, Ncol)


# ---------------------------------------------------------------------------
# Analytic per-spaxel dispersal (no wavelength grid for emission lines).
#
# The emission line's dispersed footprint has a closed form: the cube's erf
# bin integration in lambda followed by bilinear shift-and-add converges, as
# the wavelength grid densifies, to a Gaussian convolved with the triangle
# kernel of bilinear interpolation (the "tent") along the dispersion axis --
# and that convolution is exact in erf/exp terms. Evaluating it per fine
# spaxel removes the wavelength grid from the line entirely; the flat
# continuum has its own closed form (a throughput-weighted box convolution
# along the trace).
# ---------------------------------------------------------------------------


def _normal_cdf(z: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (1.0 + jax.scipy.special.erf(z / jnp.sqrt(2.0)))


def _normal_pdf(z: jnp.ndarray) -> jnp.ndarray:
    return jnp.exp(-0.5 * z * z) / jnp.sqrt(2.0 * jnp.pi)


def _normal_cdf_antiderivative(z: jnp.ndarray) -> jnp.ndarray:
    # antiderivative of the standard normal CDF: z * Phi(z) + phi(z)
    return z * _normal_cdf(z) + _normal_pdf(z)


def _bounded_cdf_antiderivative(z: jnp.ndarray) -> jnp.ndarray:
    # Psi(z) - max(z, 0) = -|z| Phi(-|z|) + phi(z): even, bounded by phi(0);
    # Phi(-|z|) via erfc avoids the 1 + erf cancellation in the tails
    az = jnp.abs(z)
    return -az * 0.5 * jax.scipy.special.erfc(az / jnp.sqrt(2.0)) + _normal_pdf(z)


def _tent_second_difference_direct(z_taps: jnp.ndarray) -> jnp.ndarray:
    # second difference of Psi(z) = z Phi(z) + phi(z) along the last axis
    psi = _normal_cdf_antiderivative(z_taps)
    return psi[..., 2:] - 2.0 * psi[..., 1:-1] + psi[..., :-2]


def _tent_second_difference_stable(
    z_taps: jnp.ndarray, inv_sigma: jnp.ndarray
) -> jnp.ndarray:
    # Psi = max(z, 0) + bounded remainder; the second difference of max(z, 0)
    # at spacing h is exactly the tent clip(h - |z_mid|, 0, h), so no
    # values of size |z| are ever differenced
    bounded = _bounded_cdf_antiderivative(z_taps)
    curved = bounded[..., 2:] - 2.0 * bounded[..., 1:-1] + bounded[..., :-2]
    h = inv_sigma[..., None] if jnp.ndim(inv_sigma) else inv_sigma
    tent = jnp.clip(h - jnp.abs(z_taps[..., 1:-1]), 0.0, h)
    return curved + tent


def _tent_second_difference(z_taps: jnp.ndarray, inv_sigma: jnp.ndarray) -> jnp.ndarray:
    """Second difference of Psi along the last axis, dispatched on dtype.

    ``z_taps[..., k]`` are consecutive tap arguments spaced ``inv_sigma``
    apart; the result has one fewer entry at each end. Float64 inputs use
    the direct second difference of ``Psi(z) = z Phi(z) + phi(z)``. Float32
    inputs use the cancellation-free split ``Psi = max(z, 0) + remainder``:
    the direct form differences values of size |z| (up to ~30) to obtain
    O(1) results and loses float32 precision, while the split form's
    intermediates stay bounded. The two agree to 1e-14 in float64; the
    stable form moves about a quarter more memory in the backward pass,
    which is why float64 keeps the direct form.
    """
    if jnp.dtype(z_taps.dtype) == jnp.dtype(jnp.float64):
        return _tent_second_difference_direct(z_taps)
    return _tent_second_difference_stable(z_taps, inv_sigma)


def gaussian_tent_profile(u: jnp.ndarray, sigma: jnp.ndarray) -> jnp.ndarray:
    """Closed form of (normalized Gaussian_sigma convolved with unit tent)(u).

    This is the wavelength-continuum limit of one spaxel's dispersed line
    profile under the current pipeline conventions: exact erf bin
    integration in lambda plus bilinear (tent) interpolation of the
    per-slice shift. ``u`` is the detector-axis distance from the center
    of the spaxel's dispersed footprint in fine pixels; ``sigma`` the
    line width in fine pixels. Both broadcast. Dimensionless; integrates
    to 1 over u.
    """
    u = jnp.asarray(u)
    sigma = jnp.asarray(sigma)
    inv_sigma = 1.0 / sigma
    z_taps = jnp.stack(
        [(u - 1.0) * inv_sigma, u * inv_sigma, (u + 1.0) * inv_sigma], axis=-1
    )
    return sigma * _tent_second_difference(z_taps, inv_sigma)[..., 0]


# ---------------------------------------------------------------------------
# Keys (1981) 6-point cubic convolution kernel along the dispersion axis.
#
# The fine grid holds point samples, so the deposit is the Gaussian line
# profile convolved with an interpolation kernel. Linear interpolation (the
# tent) adds (fine px)^2 / 6 of variance along the dispersion axis only; the
# 6-point Keys kernel reproduces cubics, so it adds none. It is piecewise
# cubic with integer knots j = -3..3 and C1, hence
#     K(u) = sum_j alpha_j (u - j)_+^3 + beta_j (u - j)_+^2,
# and (G_sigma * (. - j)_+^m)(u) = sigma^m Psi_m((u - j) / sigma) with
# Psi_m(z) = E[(z + Z)_+^m]. Splitting Psi_m = P_m(z) H(z) + R_m(z),
# P_m(z) = E[(z + Z)^m], the P_m H parts sum exactly to
# K(u) + sigma^2 / 2 K''(u) (K'' averaged at knots), evaluated directly, and
# the remainders R_m are bounded and decay like phi(z) poly(z), so float32
# never differences large terms. Taps and knots share one integer lattice:
# one erfc and one exp per lattice point, then a fixed stencil.
# ---------------------------------------------------------------------------

LINE_KERNELS = ('keys6', 'tent')

# kernel support half-width in fine pixels
_KERNEL_SUPPORT = {'keys6': 3, 'tent': 1}

# truncated-power coefficients at knots j = -3..3 (jump of K'''/6 and K''/2)
_KEYS6_ALPHA = np.array([-1, 8, -23, 32, -23, 8, -1], dtype=float) / 12.0
_KEYS6_BETA = np.array([1, -4, 5, 0, -5, 4, -1], dtype=float) / 12.0


def line_kernel_support(line_kernel: str) -> int:
    """Half-width (fine pixels) of the dispersion-axis interpolation kernel."""
    if line_kernel not in _KERNEL_SUPPORT:
        raise ValueError(
            f"line_kernel must be one of {LINE_KERNELS}, got {line_kernel!r}"
        )
    return _KERNEL_SUPPORT[line_kernel]


def keys6_kernel(u):
    """Keys 6-point cubic convolution kernel (array-API agnostic: numpy or jnp)."""
    xp = jnp if isinstance(u, jnp.ndarray) else np
    a = xp.abs(u)
    return xp.where(
        a < 1,
        (4.0 / 3.0 * a - 7.0 / 3.0) * a * a + 1.0,
        xp.where(
            a < 2,
            ((-7.0 / 12.0 * a + 3.0) * a - 59.0 / 12.0) * a + 2.5,
            xp.where(a < 3, ((a / 12.0 - 2.0 / 3.0) * a + 1.75) * a - 1.5, 0.0),
        ),
    )


def _keys6_second_derivative(u: jnp.ndarray) -> jnp.ndarray:
    # K''(u), averaged over the two sides at the knots |u| = 1, 2, 3
    a = jnp.abs(u)
    piece = jnp.where(
        a < 1,
        8.0 * a - 14.0 / 3.0,
        jnp.where(a < 2, -3.5 * a + 6.0, jnp.where(a < 3, a / 2.0 - 4.0 / 3.0, 0.0)),
    )
    piece = jnp.where(a == 1.0, 0.5 * (10.0 / 3.0 + 2.5), piece)
    piece = jnp.where(a == 2.0, 0.5 * (-1.0 - 1.0 / 3.0), piece)
    return jnp.where(a == 3.0, 0.5 * (1.0 / 6.0), piece)


def _keys6_stencil(n_taps: int, dtype) -> tuple:
    # banded matrices mapping the lattice (n_taps + 6 points) to taps
    A = np.zeros((n_taps + 6, n_taps))
    B = np.zeros((n_taps + 6, n_taps))
    for k in range(7):
        j = k - 3
        for t in range(n_taps):
            A[t - j + 3, t] = _KEYS6_ALPHA[k]
            B[t - j + 3, t] = _KEYS6_BETA[k]
    return jnp.asarray(A, dtype), jnp.asarray(B, dtype)


def _keys6_gaussian_taps(
    offset: jnp.ndarray, sigma: jnp.ndarray, halfwidth: int
) -> jnp.ndarray:
    """(Gaussian_sigma * keys6)(t - offset) at taps t = -halfwidth..halfwidth.

    ``offset`` and ``sigma`` broadcast together (shape S); returns shape
    S + (2 * halfwidth + 1,). Dimensionless; sums to 1 over a window that
    covers the profile.
    """
    dt = jnp.result_type(offset, sigma)
    n_taps = 2 * halfwidth + 1
    lattice = jnp.arange(-halfwidth - 3, halfwidth + 4, dtype=dt)
    s = sigma[..., None]
    z = (lattice - offset[..., None]) / s
    az = jnp.abs(z)
    phic = 0.5 * jax.scipy.special.erfc(az / jnp.sqrt(2.0).astype(dt))
    phi = jnp.exp(-0.5 * z * z) / jnp.sqrt(2.0 * jnp.pi).astype(dt)
    r3 = -(az * az * az + 3.0 * az) * phic + (z * z + 2.0) * phi
    r2 = jnp.sign(z) * (-(z * z + 1.0) * phic + az * phi)
    A, B = _keys6_stencil(n_taps, dt)
    remainder = (r3 * s**3) @ A + (r2 * s**2) @ B
    u = jnp.arange(-halfwidth, halfwidth + 1, dtype=dt) - offset[..., None]
    return remainder + keys6_kernel(u) + 0.5 * s * s * _keys6_second_derivative(u)


# float32 path: wide lines switch to quadrature (see _keys6_line_taps)
_KEYS6_QUADRATURE_MIN_SIGMA = 0.4
_KEYS6_QUADRATURE_NODES = 8


def _keys6_quadrature_weights(dtype) -> tuple:
    # Gauss-Legendre nodes tau_k on [0, 1] and W[k, d] = w_k K(d - tau_k) for
    # d = -2..3: lattice interval m feeds tap m + d (d = -3 gives K = 0)
    x, w = np.polynomial.legendre.leggauss(_KEYS6_QUADRATURE_NODES)
    tau, w = 0.5 * (x + 1.0), 0.5 * w
    d = np.arange(-2, 4)
    W = w[:, None] * keys6_kernel(d[None, :] - tau[:, None])
    return jnp.asarray(tau, dtype), jnp.asarray(W, dtype)


def _keys6_gaussian_taps_quadrature(
    offset: jnp.ndarray, sigma: jnp.ndarray, halfwidth: int
) -> jnp.ndarray:
    """Same quantity as ``_keys6_gaussian_taps`` by per-interval quadrature.

    On each unit lattice interval [m - offset, m + 1 - offset] the kernel
    K(t - offset - x) is an exact cubic in x, so Gauss-Legendre quadrature
    against the Gaussian needs one Gaussian per node, shared by all taps;
    each interval feeds six taps through a constant (nodes x 6) matrix. Every
    term is O(1) (no differencing), so float32 keeps ~4e-7 of peak at any
    width; the quadrature error is below 7e-10 of peak for sigma >= 0.4 fine
    px (8 nodes) and grows quickly below that.
    """
    dt = jnp.result_type(offset, sigma)
    tau, W = _keys6_quadrature_weights(dt)
    m = jnp.arange(-halfwidth - 3, halfwidth + 3, dtype=dt)
    s = sigma[..., None, None]
    x = (m[:, None] + tau[None, :]) - offset[..., None, None]
    g = jnp.exp(-0.5 * (x / s) ** 2) / (jnp.sqrt(2.0 * jnp.pi).astype(dt) * s)
    per_interval = g @ W  # (..., intervals, 6)
    n_taps = 2 * halfwidth + 1
    out = per_interval[..., 5 : 5 + n_taps, 0]  # d = -2: interval index t + 5
    for col in range(1, 6):
        lo = 5 - col
        out = out + per_interval[..., lo : lo + n_taps, col]
    return out


def _keys6_line_taps(
    offset: jnp.ndarray, sigma: jnp.ndarray, halfwidth: int
) -> jnp.ndarray:
    """keys6 line profile at taps, dispatched on dtype.

    Float64 uses the exact truncated-power closed form at every width.
    Float32 uses it below sigma = 0.4 fine px and the quadrature form at and
    above: the closed form's float32 error grows ~sigma^3 (1.2e-4 of peak at
    sigma 2.6), the quadrature's stays ~4e-7; the two agree to 7e-10 of
    peak at the switch.
    """
    closed = _keys6_gaussian_taps(offset, sigma, halfwidth)
    if jnp.dtype(jnp.result_type(offset, sigma)) == jnp.dtype(jnp.float64):
        return closed
    quad = _keys6_gaussian_taps_quadrature(offset, sigma, halfwidth)
    wide = (sigma >= _KEYS6_QUADRATURE_MIN_SIGMA)[..., None]
    return jnp.where(wide, quad, closed)


def gaussian_keys6_profile(u: jnp.ndarray, sigma: jnp.ndarray) -> jnp.ndarray:
    """Closed form of (normalized Gaussian_sigma convolved with keys6)(u).

    The keys6 analogue of ``gaussian_tent_profile``: the dispersed line
    profile of one spaxel, ``u`` the detector-axis distance from the
    footprint centre in fine pixels, ``sigma`` the line width in fine
    pixels. Both broadcast. Dimensionless; integrates to 1 over u.
    """
    u = jnp.asarray(u)
    sigma = jnp.asarray(sigma)
    u, sigma = jnp.broadcast_arrays(u, sigma)
    # one tap at offset -u reproduces the profile at u
    return _keys6_gaussian_taps(-u, sigma, 0)[..., 0]


def line_dispersion_offsets(
    lambda_sys: jnp.ndarray,
    lambda_ref: float,
    v_los: jnp.ndarray,
    sigma_kms: jnp.ndarray,
    dispersion: float,
    oversample: int,
) -> tuple:
    """Per-spaxel footprint centre ``xi`` and width ``sigma_s`` in fine pixels.

    ``xi = (lambda_obs - lambda_ref) / dispersion * oversample`` with
    ``lambda_obs = lambda_sys * (1 + v_los / c)``, evaluated as the systemic
    offset ``lambda_sys - lambda_ref`` (one scalar) plus the small Doppler
    term ``lambda_sys * v_los / c`` per spaxel, so no per-spaxel absolute
    wavelength (~1e3 nm) is ever differenced. In float32 that keeps ``xi``
    to ~1e-6 fine pixels instead of ~1e-3 (one float32 ulp of 1300 nm is
    28 km/s / 1000); in float64 the reordering is round-off level.

    Parameters
    ----------
    lambda_sys : scalar
        Systemic line wavelength ``lambda_rest * (1 + z)`` (nm).
    lambda_ref : float
        Grism zero-offset wavelength (nm).
    v_los : array
        Line-of-sight velocity per spaxel (km/s).
    sigma_kms : scalar
        Velocity dispersion (km/s).
    dispersion : float
        nm per coarse pixel.
    oversample : int
        Fine pixels per coarse pixel.

    Returns
    -------
    (xi, sigma_s)
        Fine-pixel footprint centre offset and Gaussian width per spaxel.
    """
    scale = oversample / dispersion  # fine pixels per nm
    doppler_nm = lambda_sys * (v_los / C_KMS)
    xi = ((lambda_sys - lambda_ref) + doppler_nm) * scale
    sigma_s = (lambda_sys + doppler_nm) * (sigma_kms / C_KMS) * scale
    return xi, sigma_s


def _check_line_width(sigma_s: jnp.ndarray) -> None:
    # traced widths are kept positive by the dispersion prior floor
    if isinstance(sigma_s, jax.core.Tracer):
        return
    smin = float(jnp.min(sigma_s))
    if not smin > 0.0:
        raise ValueError(
            f"line width sigma_s must be > 0 fine pixels, got min {smin} "
            "(zero velocity dispersion makes the closed-form deposit 0/0)"
        )


def _line_deposit(
    amp: jnp.ndarray,
    offset: jnp.ndarray,
    sigma_s: jnp.ndarray,
    halfwidth: int,
    line_kernel: str,
) -> jnp.ndarray:
    # amp times the line profile at taps t = -halfwidth..halfwidth around offset
    if line_kernel == 'keys6':
        return amp[..., None] * _keys6_line_taps(offset, sigma_s, halfwidth)
    if line_kernel == 'tent':
        taps = jnp.arange(-halfwidth - 1, halfwidth + 2, dtype=amp.dtype)
        inv_sigma = 1.0 / sigma_s
        z_taps = (taps - offset[..., None]) * inv_sigma[..., None]
        return (amp * sigma_s)[..., None] * _tent_second_difference(z_taps, inv_sigma)
    raise ValueError(f"line_kernel must be one of {LINE_KERNELS}, got {line_kernel!r}")


def disperse_line_analytic(
    I_line: jnp.ndarray,
    xi: jnp.ndarray,
    sigma_s: jnp.ndarray,
    halfwidth: int,
    weight: jnp.ndarray = None,
    line_kernel: str = 'keys6',
) -> jnp.ndarray:
    """Disperse one emission line in closed form, all spaxels and taps at once.

    Each source spaxel (r, j) contributes its line flux
    ``I_line[r, j] * weight[r, j]`` to the dispersed image, spread along
    the dispersion axis (detector +x) within its own row as the line
    profile (``gaussian_keys6_profile`` or ``gaussian_tent_profile``, per
    ``line_kernel``) centered ``xi[r, j]`` fine pixels from the source
    column -- the line's dispersed footprint. Flux carried beyond
    the stamp edge is dropped, matching ``disperse_cube``'s
    mode='constant' pull semantics.

    Parameters
    ----------
    I_line : jnp.ndarray
        Line surface brightness on the (fine) spatial grid, shape
        (Nrow, Ncol).
    xi : jnp.ndarray
        Footprint-center offset per spaxel in fine pixels along +x:
        ``(lambda_obs - lambda_ref) / dispersion * oversample``.
    sigma_s : jnp.ndarray
        Line width per spaxel in fine pixels:
        ``sigma_lambda / dispersion * oversample``.
    halfwidth : int
        Static half-width, in fine pixels, of the window each spaxel's
        flux is spread over. Must cover ``max|xi| + ~4 max(sigma_s)``
        plus the kernel support (``line_kernel_support``); flux beyond
        the window is dropped (erfc-small when sized from priors or
        concrete parameter values).
    weight : jnp.ndarray, optional
        Per-spaxel multiplier (throughput evaluated at each spaxel's
        observed wavelength). None = 1.
    line_kernel : str, default 'keys6'
        Interpolation kernel along the dispersion axis: ``'keys6'`` (adds
        no line broadening) or ``'tent'`` (linear interpolation, adds
        (fine px)^2 / 6 of variance; kept to reproduce earlier runs).

    Returns
    -------
    jnp.ndarray
        Dispersed line image, same shape as ``I_line`` (dimensionless
        profile times SB -- same units as ``I_line``).
    """
    if halfwidth < 1:
        raise ValueError(f"halfwidth must be >= 1, got {halfwidth}")
    _check_line_width(sigma_s)
    amp = I_line if weight is None else I_line * weight
    n = I_line.shape[1]
    # all taps at once: a (row, col, tap) tensor of each spaxel's deposit at
    # offset w, then one gather collects the deposits landing on each output
    # column (out-of-stamp sources masked, matching the constant-mode pull
    # semantics)
    deposit = _line_deposit(amp, xi, sigma_s, halfwidth, line_kernel)
    col = jnp.arange(n)
    tap = jnp.arange(2 * halfwidth + 1)
    src_col = col[:, None] - tap[None, :] + halfwidth
    valid = (src_col >= 0) & (src_col < n)
    gathered = deposit[:, jnp.clip(src_col, 0, n - 1), tap[None, :]]
    return jnp.sum(jnp.where(valid[None], gathered, 0.0), axis=-1)


def disperse_line_analytic_local(
    I_line: jnp.ndarray,
    xi: jnp.ndarray,
    sigma_s: jnp.ndarray,
    halfwidth: int,
    weight: jnp.ndarray = None,
    line_kernel: str = 'keys6',
) -> jnp.ndarray:
    """Closed-form line dispersal with a per-spaxel window (scatter-add).

    Same model as ``disperse_line_analytic``: spaxel (r, j) spreads
    ``I_line * weight`` along +x as the ``line_kernel`` line profile
    centred ``xi[r, j]`` fine pixels from its column. Here the ``2 * halfwidth + 1``
    taps are centred on ``round(xi)`` for each spaxel instead of on the
    source column, so ``halfwidth`` only has to cover the profile width
    (see ``render.local_line_window_halfwidth_for_priors``). Deposits land
    by scatter-add; flux beyond the stamp edge is dropped. The tap set
    changes when ``xi`` crosses a half-integer, by the size of the tail
    outside the window (below 1e-9 of the peak for a six-sigma window).
    """
    if halfwidth < 1:
        raise ValueError(f"halfwidth must be >= 1, got {halfwidth}")
    _check_line_width(sigma_s)
    amp = I_line if weight is None else I_line * weight
    nrow, n = I_line.shape
    xi_round = jnp.round(xi)
    frac = xi - xi_round
    deposit = _line_deposit(amp, frac, sigma_s, halfwidth, line_kernel)
    offsets = jnp.arange(-halfwidth, halfwidth + 1)
    dest = (
        jnp.arange(n)[None, :, None]
        + xi_round[..., None].astype(jnp.int32)
        + offsets[None, None, :]
    )
    valid = (dest >= 0) & (dest < n)
    rows = jnp.broadcast_to(jnp.arange(nrow)[:, None, None], dest.shape)
    return (
        jnp.zeros((nrow, n), I_line.dtype)
        .at[rows, jnp.clip(dest, 0, n - 1)]
        .add(jnp.where(valid, deposit, 0.0))
    )


def _tent_running_integral(t: np.ndarray) -> np.ndarray:
    """Integral of the unit tent from -inf to t (numpy, precompute only)."""
    p2 = lambda z: 0.5 * np.square(np.clip(z, 0.0, None))  # noqa: E731
    return p2(t + 1.0) - 2.0 * p2(t) + p2(t - 1.0)


def _keys6_running_integral(t: np.ndarray) -> np.ndarray:
    """Integral of the keys6 kernel from -inf to t (numpy, precompute only)."""
    t = np.asarray(t, dtype=float)
    # 2-point Gauss-Legendre is exact for the cubic pieces
    nodes = np.array([-1.0, 1.0]) / np.sqrt(3.0)

    def seg(a, b):
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        return half * keys6_kernel(mid[..., None] + half[..., None] * nodes).sum(-1)

    tc = np.clip(t, -3.0, 3.0)
    lo = np.floor(tc)
    full = np.zeros_like(tc)
    for j in range(-3, 3):
        full = full + np.where(
            lo > j, seg(np.full_like(tc, j), np.full_like(tc, j + 1)), 0.0
        )
    return full + seg(lo, tc)


def _kernel_running_integral(t: np.ndarray, line_kernel: str) -> np.ndarray:
    if line_kernel == 'keys6':
        return _keys6_running_integral(t)
    if line_kernel == 'tent':
        return _tent_running_integral(t)
    raise ValueError(f"line_kernel must be one of {LINE_KERNELS}, got {line_kernel!r}")


def _kernel_values(u: np.ndarray, line_kernel: str) -> np.ndarray:
    if line_kernel == 'keys6':
        return keys6_kernel(np.asarray(u, dtype=float))
    if line_kernel == 'tent':
        return np.clip(1.0 - np.abs(u), 0.0, None)
    raise ValueError(f"line_kernel must be one of {LINE_KERNELS}, got {line_kernel!r}")


def continuum_trace_kernel(
    grism_pars: GrismPars,
    lambda_grid: jnp.ndarray,
    oversample: int,
    integration_window: Optional[Tuple[float, float]] = None,
    line_kernel: str = 'keys6',
) -> tuple:
    """Precompute the exact continuum trace kernel (numpy, static).

    A flat-in-lambda continuum disperses to a (throughput-weighted) box
    convolution along the dispersion axis of the image reconstructed with
    the ``line_kernel`` interpolant K:
    ``D[r, q] = sum_j I_cont[r, j] * kernel[q - j - m_lo]``. The kernel is

        kernel(m) = (dispersion / oversample) *
                    integral_{s_min}^{s_max} T(lambda(s)) K(m - s) ds

    with s the trace coordinate in fine pixels over the wavelength window
    [lambda_lo, lambda_hi]. Flat throughput uses the exact closed form; a
    sampled throughput is integrated per unit-s segment with 16-point
    Gauss-Legendre (smooth-T assumption; exact to numerical precision for
    physically smooth bandpasses).

    Parameters
    ----------
    lambda_grid : array
        Wavelength samples (nm). When ``integration_window`` is None these
        also define the integration limits (``[lambda_grid[0],
        lambda_grid[-1]]``, the window the slice method integrates with
        trapezoid weights). When ``integration_window`` is given, this
        array serves only as the throughput lookup table; throughput
        outside its range is held at the nearest endpoint value
        (``np.interp`` default), accurate for the gentle throughput
        variation over a widened stamp-scale window.
    integration_window : (float, float), optional
        Explicit ``(lambda_lo, lambda_hi)`` integration limits (nm),
        decoupled from the throughput table. Used to widen the continuum
        trace beyond the line window so it fills the stamp (see
        ``RenderConfig.continuum_fills_stamp``) without resampling the
        throughput array. When None, falls back to the lambda_grid
        endpoints (legacy behavior).
    line_kernel : str, default 'keys6'
        Interpolation kernel K along the dispersion axis (``'keys6'`` or
        ``'tent'``), matching the line deposit.

    Returns
    -------
    (np.ndarray, int)
        Kernel values at integer offsets and the first offset ``m_lo``.
    """
    lam = np.asarray(lambda_grid, dtype=float)
    scale = grism_pars.dispersion / oversample  # nm per fine pixel
    if integration_window is None:
        lam_lo, lam_hi = lam[0], lam[-1]
    else:
        lam_lo, lam_hi = integration_window
    s_min = (lam_lo - grism_pars.lambda_ref) / grism_pars.dispersion * oversample
    s_max = (lam_hi - grism_pars.lambda_ref) / grism_pars.dispersion * oversample
    support = line_kernel_support(line_kernel)
    m_lo = int(np.floor(s_min)) - support
    m_hi = int(np.ceil(s_max)) + support
    m = np.arange(m_lo, m_hi + 1, dtype=float)

    if grism_pars.throughput is None:
        kern = scale * (
            _kernel_running_integral(m - s_min, line_kernel)
            - _kernel_running_integral(m - s_max, line_kernel)
        )
        return kern, m_lo

    # throughput-weighted: integrate per unit-s segment (kernel knots sit on
    # integer s) with fixed-order Gauss-Legendre
    T_samples = np.asarray(grism_pars.throughput, dtype=float)
    nodes, gl_weights = np.polynomial.legendre.leggauss(16)
    breaks = np.unique(
        np.concatenate([[s_min, s_max], np.arange(np.ceil(s_min), np.floor(s_max) + 1)])
    )
    kern = np.zeros_like(m)
    for a, b in zip(breaks[:-1], breaks[1:]):
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        s = mid + half * nodes
        lam_s = grism_pars.lambda_ref + s * grism_pars.dispersion / oversample
        T_s = np.interp(lam_s, lam, T_samples)
        kv = _kernel_values(m[:, None] - s[None, :], line_kernel)
        kern += half * (kv * (T_s * gl_weights)[None, :]).sum(axis=1)
    return scale * kern, m_lo


def disperse_continuum_analytic(
    I_cont: jnp.ndarray, kernel: np.ndarray, m_lo: int
) -> jnp.ndarray:
    """Disperse a flat-in-lambda continuum with a precomputed trace kernel.

    ``D[r, q] = sum_j I_cont[r, j] * kernel[q - j - m_lo]`` per row --
    exact closed form of the wavelength-continuum limit (no slices).
    ``I_cont`` is a spectral-density surface brightness [SB/nm]; the
    kernel carries the nm-per-fine-pixel scale so the output is SB.
    """
    n = I_cont.shape[1]
    L = len(kernel)
    kern = jnp.asarray(kernel)
    # D[q] = full[q - m_lo] with full the length n + L - 1 convolution;
    # slice bounds are static python ints, padded where the trace window
    # extends past the stamp
    start = -m_lo
    pad_left = max(0, -start)
    pad_right = max(0, (start + n) - (n + L - 1))

    def row_conv(row):
        full = jnp.convolve(row, kern, mode='full')
        full = jnp.pad(full, (pad_left, pad_right))
        return full[start + pad_left : start + pad_left + n]

    return jax.vmap(row_conv)(I_cont)
