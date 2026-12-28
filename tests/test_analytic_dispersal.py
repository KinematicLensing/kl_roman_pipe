"""Tests for closed-form (analytic) grism dispersal.

The analytic path is the exact n_lambda -> infinity limit of the slice
method under identical conventions (erf bin integration in wavelength +
bilinear interpolation of the per-slice shift), so a dense slice render
must converge toward it and any residual is the slice reference's own
O(ds^2) discretization error.
"""

import dataclasses

import numpy as np
import pytest
import jax
import jax.numpy as jnp
import galsim
from astropy.wcs import WCS
from scipy.integrate import quad

from kl_pipe.dispersion import (
    _normal_cdf_antiderivative,
    build_grism_pars_for_line,
    continuum_trace_kernel,
    disperse_continuum_analytic,
    disperse_line_analytic,
    disperse_line_analytic_local,
    gaussian_keys6_profile,
    gaussian_tent_profile,
)
from kl_pipe.intensity import InclinedExponentialModel
from kl_pipe.lines import LINE_LAMBDAS
from kl_pipe.observation import build_grism_obs
from kl_pipe.parameters import ImagePars
from kl_pipe.render import RenderConfig
from kl_pipe.source import SourceModel, EmissionLine
from kl_pipe.velocity import CenteredVelocityModel


TRUE_PARS = {
    'cosi': 0.6,
    'theta_int': np.pi / 4,
    'g1': 0.02,
    'g2': -0.01,
    'vel.v0': 10.0,
    'vel.vcirc': 200.0,
    'vel.rscale': 0.3,
    'Halpha.flux': 100.0,
    'Halpha.rscale': 0.25,
    'Halpha.h_over_r': 0.1,
    'Halpha.x0': 0.0,
    'Halpha.y0': 0.0,
    'Halpha.dispersion': 50.0,
    'Halpha.cont.flux_per_nm': 25.0,
    'Halpha.cont.rscale': 0.25,
    'Halpha.cont.h_over_r': 0.1,
    'Halpha.cont.x0': 0.0,
    'Halpha.cont.y0': 0.0,
    'z': 1.0,
}

# equivalence bounds vs a dense n=501 slice reference (16x16, os=3).
# Measured 2026-07-06 (measure-then-freeze, ~4x headroom): full scene
# max 2.1e-5, line-only 2.7e-5, ramp-throughput 1.9e-4 of peak; the
# residual is the n=501 reference's own convergence error, so growth
# past these bounds means one of the paths changed behavior.
MAX_TOL_FLAT = 1e-4
MAX_TOL_RAMP = 7e-4
FLUX_TOL = 1e-4


@pytest.fixture(scope='module')
def scene():
    ip = ImagePars(shape=(16, 16), pixel_scale=0.11, indexing='ij')
    gp = build_grism_pars_for_line(
        LINE_LAMBDAS['Halpha'], redshift=1.0, image_pars=ip, dispersion=1.1
    )
    psf = galsim.Gaussian(fwhm=0.18)
    source = SourceModel(
        velocity_model=CenteredVelocityModel(),
        emission_lines={
            'Halpha': EmissionLine(
                intensity=InclinedExponentialModel(),
                continuum=InclinedExponentialModel(),
            )
        },
    )
    return ip, gp, psf, source


class TestGaussianTentProfile:
    def test_matches_quadrature(self):
        # closed form vs adaptive quadrature of Gaussian x triangle kernel
        for u, sig in [(0.0, 0.5), (1.3, 0.2), (-2.1, 1.5), (0.7, 3.0)]:

            def integrand(x):
                g = np.exp(-0.5 * (x / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
                return g * max(1.0 - abs(u - x), 0.0)

            num, _ = quad(integrand, u - 1.0, u + 1.0, limit=200, epsabs=1e-14)
            ana = float(gaussian_tent_profile(jnp.asarray(u), jnp.asarray(sig)))
            assert abs(num - ana) < 1e-12

    def test_narrow_limit_is_tent(self):
        # sigma -> 0 reduces to the bare triangle kernel of bilinear
        # interpolation (a zero-width line lands on one sub-pixel position)
        u = jnp.linspace(-2.0, 2.0, 41)
        sigma = 1e-7
        prof = gaussian_tent_profile(u, jnp.asarray(sigma))
        tent = jnp.clip(1.0 - jnp.abs(u), 0.0, None)
        # deviation is O(sigma) at the tent kinks (Gaussian rounding)
        np.testing.assert_allclose(np.asarray(prof), np.asarray(tent), atol=sigma)

    def test_normalization(self):
        # unit flux: samples along the dispersion axis sum to 1 at any
        # sub-pixel center offset (translates of the triangle kernel sum to 1)
        u = jnp.arange(-40, 41, dtype=float)
        for frac in (0.0, 0.3, 0.77):
            total = float(gaussian_tent_profile(u - frac, jnp.asarray(1.8)).sum())
            assert abs(total - 1.0) < 1e-12


def _disperse_line_reference(
    I_line, xi, sigma_s, halfwidth, weight=None, line_kernel='tent'
):
    """Per-tap scatter-add form of the closed-form line dispersal.

    Tent: same arithmetic as ``disperse_line_analytic`` (rolling second
    difference of Psi, one tap at a time). Keys6: the single-point profile
    ``gaussian_keys6_profile`` evaluated tap by tap. The production all-taps
    gather must match either to floating-point roundoff.
    """
    amp = I_line if weight is None else I_line * weight
    n = I_line.shape[1]
    out = jnp.zeros_like(I_line)
    if line_kernel == 'keys6':
        for w in range(-halfwidth, halfwidth + 1):
            term = amp * gaussian_keys6_profile(w - xi, sigma_s)
            if w == 0:
                out = out + term
            elif w > 0:
                out = out.at[:, w:].add(term[:, : n - w])
            else:
                out = out.at[:, :w].add(term[:, -w:])
        return out
    inv_sigma = 1.0 / sigma_s
    amp_sigma = amp * sigma_s
    P_prev = _normal_cdf_antiderivative((-halfwidth - 1 - xi) * inv_sigma)
    P_cur = _normal_cdf_antiderivative((-halfwidth - xi) * inv_sigma)
    for w in range(-halfwidth, halfwidth + 1):
        P_next = _normal_cdf_antiderivative((w + 1 - xi) * inv_sigma)
        term = amp_sigma * (P_next - 2.0 * P_cur + P_prev)
        if w == 0:
            out = out + term
        elif w > 0:
            out = out.at[:, w:].add(term[:, : n - w])
        else:
            out = out.at[:, :w].add(term[:, -w:])
        P_prev, P_cur = P_cur, P_next
    return out


def _keys6_np(u):
    a = abs(u)
    if a < 1:
        return (4 / 3 * a - 7 / 3) * a * a + 1
    if a < 2:
        return ((-7 / 12 * a + 3) * a - 59 / 12) * a + 2.5
    if a < 3:
        return ((a / 12 - 2 / 3) * a + 1.75) * a - 1.5
    return 0.0


class TestGaussianKeys6Profile:
    """Closed form of Gaussian * keys6 against independent quadrature."""

    @pytest.mark.parametrize('sig', [0.02, 0.06, 0.3, 1.5, 3.0])
    def test_matches_quadrature(self, sig):
        # 40-digit mpmath quadrature split at the kernel knots (scipy quad's
        # own error reaches ~1e-11 at wide sigma); measured 2026-12-11 max
        # deviation 4e-15, bound 1e-13
        import mpmath as mp

        mp.mp.dps = 40

        def k6(a):
            a = abs(a)
            if a < 1:
                return (mp.mpf(4) / 3 * a - mp.mpf(7) / 3) * a * a + 1
            if a < 2:
                return ((-mp.mpf(7) / 12 * a + 3) * a - mp.mpf(59) / 12) * a + 2.5
            if a < 3:
                return ((a / 12 - mp.mpf(2) / 3) * a + mp.mpf(7) / 4) * a - 1.5
            return mp.mpf(0)

        for u in (0.0, 0.37, -1.0, 2.6, -3.4):

            def integrand(x, u=u):
                g = mp.exp(-(x**2) / (2 * sig**2)) / (sig * mp.sqrt(2 * mp.pi))
                return g * k6(u - x)

            num = mp.quad(integrand, [u + k for k in range(-3, 4)])
            ana = float(gaussian_keys6_profile(jnp.asarray(u), jnp.asarray(sig)))
            assert abs(float(num) - ana) < 1e-13, (u, sig, float(num), ana)

    def test_float32_matches_float64(self):
        # stable split: float32 never differences large terms; measured
        # 2026-12-11 max 4.5e-7 at unit peak over these widths, bound 5e-6
        from kl_pipe.dispersion import _keys6_gaussian_taps

        for sig in (0.02, 0.1, 0.6, 2.0):
            for off in (-0.5, 0.0, 0.31, 2.7):
                p64 = _keys6_gaussian_taps(jnp.asarray([off]), jnp.asarray([sig]), 12)
                p32 = _keys6_gaussian_taps(
                    jnp.asarray([off], jnp.float32), jnp.asarray([sig], jnp.float32), 12
                )
                assert p32.dtype == jnp.float32
                assert float(jnp.max(jnp.abs(p32 - p64))) < 5e-6

    def test_quadrature_form_matches_closed_form(self):
        # float32 path for sigma >= 0.4: per-interval Gauss-Legendre against
        # the exact closed form in float64; measured 2026-12-11 max 6.9e-10
        # of peak at sigma 0.4 (1e-14 at sigma 1), bound 1e-8
        from kl_pipe.dispersion import (
            _keys6_gaussian_taps,
            _keys6_gaussian_taps_quadrature,
        )

        rng = np.random.default_rng(3)
        for sig in (0.4, 0.6, 1.0, 2.6):
            off = jnp.asarray(rng.uniform(-6.0, 6.0, 64))
            s = jnp.full(64, sig)
            closed = np.asarray(_keys6_gaussian_taps(off, s, 15))
            quad_ = np.asarray(_keys6_gaussian_taps_quadrature(off, s, 15))
            assert np.abs(quad_ - closed).max() / np.abs(closed).max() < 1e-8, sig

    def test_float32_dispatch_wide_lines(self):
        # float32 uses the quadrature form at sigma >= 0.4: error stays at
        # round-off where the closed form alone reached 1.2e-4 of peak at
        # sigma 2.6 (measured 2026-12-11: dispatched <= 4.2e-7), bound 2e-6
        from kl_pipe.dispersion import _keys6_line_taps

        rng = np.random.default_rng(4)
        for sig in (0.2, 0.39, 0.4, 1.0, 2.6):
            off = rng.uniform(-6.0, 6.0, 64)
            s = np.full(64, sig)
            ref = np.asarray(_keys6_line_taps(jnp.asarray(off), jnp.asarray(s), 15))
            got = np.asarray(
                _keys6_line_taps(
                    jnp.asarray(off, jnp.float32), jnp.asarray(s, jnp.float32), 15
                )
            )
            assert got.dtype == np.float32
            assert np.abs(got - ref).max() / np.abs(ref).max() < 2e-6, sig

    def test_gradients_match_finite_differences(self):
        def f(off, sig):
            return gaussian_keys6_profile(jnp.asarray(1.3) - off, sig)

        for off, sig in ((0.2, 0.3), (-0.4, 0.05), (0.0, 1.7)):
            g = jax.grad(f, argnums=(0, 1))(jnp.asarray(off), jnp.asarray(sig))
            h = 1e-6
            fd_off = (f(off + h, sig) - f(off - h, sig)) / (2 * h)
            fd_sig = (f(off, sig + h) - f(off, sig - h)) / (2 * h)
            assert abs(float(g[0] - fd_off)) < 1e-7
            assert abs(float(g[1] - fd_sig)) < 1e-7


class TestDepositedLineWidth:
    """The deposit carries exactly the physical line width (keys6) or adds 1/6 (tent).

    Point-source line at sub-pixel offset xi with width sigma (fine px):
    on the integer taps, the deposited flux sums to 1, its centroid is xi and
    its variance is sigma^2 for keys6 (it reproduces quadratics) at every
    width and phase. The tent adds the Gaussian average of f(1 - f) (f the
    fractional position), which is positive and averages to exactly 1/6 over
    uniform sub-pixel phase.
    """

    @pytest.mark.parametrize('sigma', [0.03, 0.1, 0.36, 0.7, 2.0])
    def test_moments(self, sigma):
        taps = jnp.arange(-30, 31, dtype=float)
        excess = []
        # 200 uniform phases: the sigma -> 0 phase average is
        # (N^2 - 1) / (6 N^2), within 5e-6 of 1/6 at N = 200
        for xi in np.arange(200) / 200.0 - 0.5:
            for kernel, prof in (
                ('keys6', gaussian_keys6_profile),
                ('tent', gaussian_tent_profile),
            ):
                w = np.asarray(prof(taps - xi, jnp.asarray(sigma)))
                d = np.asarray(taps) - xi
                m0, m1, m2 = w.sum(), (w * d).sum(), (w * d * d).sum()
                assert abs(m0 - 1.0) < 1e-12
                assert abs(m1) < 1e-12
                if kernel == 'keys6':
                    assert abs(m2 - sigma**2) < 1e-12, (xi, m2)
                else:
                    assert m2 - sigma**2 > 0.0
                    excess.append(m2 - sigma**2)
        assert abs(np.mean(excess) - 1.0 / 6.0) < 1e-5


class TestSliceKeys6Resampling:
    def test_reproduces_cubics_and_integer_shifts(self):
        from kl_pipe.dispersion import _map_coordinates_keys6

        Y, X = np.meshgrid(np.arange(20.0), np.arange(24.0), indexing='ij')
        img = jnp.asarray(0.3 * X**3 - X * Y + 2 * Y**2)
        dy, dx = -0.37, 0.61
        out = np.asarray(_map_coordinates_keys6(img, jnp.array([Y + dy, X + dx])))
        ref = 0.3 * (X + dx) ** 3 - (X + dx) * (Y + dy) + 2 * (Y + dy) ** 2
        # interior (6-tap stencil inside the stamp); relative to values ~4e3
        assert np.abs(out - ref)[4:-4, 4:-4].max() < 1e-10
        same = np.asarray(_map_coordinates_keys6(img, jnp.array([Y, X])))
        assert np.abs(same - np.asarray(img)).max() < 1e-10

    def test_zero_outside_stamp(self):
        from kl_pipe.dispersion import _map_coordinates_keys6

        img = jnp.ones((8, 8))
        far = jnp.array([jnp.full((2, 2), 4.0), jnp.full((2, 2), 30.0)])
        assert float(jnp.abs(_map_coordinates_keys6(img, far)).max()) == 0.0


class TestContinuumKernelKeys6:
    def test_flat_kernel_matches_quadrature_and_flux(self, scene):
        _, gp, _, _ = scene
        lam = np.linspace(gp.lambda_ref - 3.0, gp.lambda_ref + 3.0, 7)
        kern, m_lo = continuum_trace_kernel(gp, lam, 3, line_kernel='keys6')
        scale = gp.dispersion / 3
        s_min = (lam[0] - gp.lambda_ref) / scale
        s_max = (lam[-1] - gp.lambda_ref) / scale
        import mpmath as mp

        mp.mp.dps = 30
        for i in (0, 3, len(kern) // 2, len(kern) - 1):
            m = m_lo + i
            knots = [m + k for k in range(-3, 4) if s_min < m + k < s_max]
            num = mp.quad(lambda x: _keys6_np(float(m - x)), [s_min, *knots, s_max])
            assert abs(kern[i] - scale * float(num)) < 1e-12
        assert abs(kern.sum() - scale * (s_max - s_min)) < 1e-10


class TestLineDispersalGather:
    """The all-taps gather equals the per-tap scatter reference to roundoff."""

    @pytest.mark.parametrize('line_kernel', ['keys6', 'tent'])
    @pytest.mark.parametrize('halfwidth', [1, 5, 23, 40])
    @pytest.mark.parametrize('use_weight', [False, True])
    def test_matches_scatter_reference(self, halfwidth, use_weight, line_kernel):
        rng = np.random.default_rng(halfwidth + int(use_weight))
        shape = (12, 30)  # halfwidth 40 exceeds the stamp width on purpose
        I_line = jnp.asarray(rng.uniform(0.0, 1.0, shape))
        xi = jnp.asarray(rng.uniform(-8.0, 8.0, shape))
        sigma_s = jnp.asarray(rng.uniform(0.6, 3.0, shape))
        weight = jnp.asarray(rng.uniform(0.5, 1.5, shape)) if use_weight else None
        got = disperse_line_analytic(
            I_line, xi, sigma_s, halfwidth, weight=weight, line_kernel=line_kernel
        )
        ref = _disperse_line_reference(
            I_line, xi, sigma_s, halfwidth, weight=weight, line_kernel=line_kernel
        )
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(ref), rtol=0, atol=1e-13 * float(jnp.max(ref))
        )

    @pytest.mark.parametrize('line_kernel', ['keys6', 'tent'])
    def test_gradients_match_scatter_reference(self, line_kernel):
        rng = np.random.default_rng(7)
        shape = (10, 24)
        I_line = jnp.asarray(rng.uniform(0.0, 1.0, shape))
        xi = jnp.asarray(rng.uniform(-6.0, 6.0, shape))
        sigma_s = jnp.asarray(rng.uniform(0.6, 3.0, shape))
        target = jnp.asarray(rng.normal(size=shape))

        def loss(fn, I, x, s):
            return jnp.sum((fn(I, x, s, 12, line_kernel=line_kernel) - target) ** 2)

        g_got = jax.grad(
            lambda *a: loss(disperse_line_analytic, *a), argnums=(0, 1, 2)
        )(I_line, xi, sigma_s)
        g_ref = jax.grad(
            lambda *a: loss(_disperse_line_reference, *a), argnums=(0, 1, 2)
        )(I_line, xi, sigma_s)
        for a, b in zip(g_got, g_ref):
            scale = float(jnp.max(jnp.abs(b)))
            np.testing.assert_allclose(
                np.asarray(a), np.asarray(b), rtol=0, atol=1e-13 * scale
            )


# local window vs global window (wide enough to truncate nothing) on random
# fields with sigma_s <= 2.6 and a six-sigma local half-width: measured
# 2026-09-04 over three seeds, image <= 1.2e-12 of peak, gradient <= 3.5e-11
# relative (the dropped tail beyond 6 sigma); budgets 10x, rounded up
LOCAL_IMAGE_TOL = 2e-11
LOCAL_GRAD_TOL = 4e-10


class TestLineDispersalLocalWindow:
    """Per-spaxel window (scatter-add on round(xi)) vs the global gather."""

    SIGMA_MAX = 2.6
    LOCAL_HW = int(np.ceil(6 * SIGMA_MAX)) + 2  # the production sizing rule

    def _fields(self, seed, shape=(12, 40)):
        rng = np.random.default_rng(seed)
        I_line = jnp.asarray(rng.uniform(0.0, 1.0, shape))
        xi = jnp.asarray(rng.uniform(-12.0, 12.0, shape))
        sigma_s = jnp.asarray(rng.uniform(0.6, self.SIGMA_MAX, shape))
        weight = jnp.asarray(rng.uniform(0.5, 1.5, shape))
        return I_line, xi, sigma_s, weight

    @pytest.mark.parametrize('use_weight', [False, True])
    def test_matches_global_window(self, use_weight):
        I_line, xi, sigma_s, weight = self._fields(1 + int(use_weight))
        w = weight if use_weight else None
        # global half-width covering max|xi| + 6 sigma so it drops nothing either
        ref = disperse_line_analytic(I_line, xi, sigma_s, 30, weight=w)
        got = disperse_line_analytic_local(I_line, xi, sigma_s, self.LOCAL_HW, weight=w)
        peak = float(jnp.max(jnp.abs(ref)))
        assert float(jnp.max(jnp.abs(got - ref))) / peak < LOCAL_IMAGE_TOL
        assert abs(float(got.sum() - ref.sum())) / float(ref.sum()) < LOCAL_IMAGE_TOL

    def test_gradients_match_global_window(self):
        I_line, xi, sigma_s, weight = self._fields(3)
        cot = jnp.asarray(np.random.default_rng(4).normal(size=I_line.shape))

        def loss(fn, hw):
            return lambda a, x, s: jnp.sum(cot * fn(a, x, s, hw, weight=weight))

        g_ref = jax.grad(loss(disperse_line_analytic, 30), argnums=(0, 1, 2))(
            I_line, xi, sigma_s
        )
        g_loc = jax.grad(
            loss(disperse_line_analytic_local, self.LOCAL_HW), argnums=(0, 1, 2)
        )(I_line, xi, sigma_s)
        for a, b in zip(g_loc, g_ref):
            assert float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b))) < LOCAL_GRAD_TOL

    def test_gradient_matches_finite_difference(self):
        I_line, xi, sigma_s, weight = self._fields(5)
        rng = np.random.default_rng(6)
        cot = jnp.asarray(rng.normal(size=I_line.shape))
        args = [I_line, xi, sigma_s]
        direction = [jnp.asarray(rng.normal(size=I_line.shape)) for _ in args]

        @jax.jit
        def loss(a, x, s):
            return jnp.sum(cot * disperse_line_analytic_local(a, x, s, self.LOCAL_HW))

        grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*args)
        directional = sum(float(jnp.sum(g * d)) for g, d in zip(grads, direction))
        eps = 1e-6
        plus = float(loss(*[a + eps * d for a, d in zip(args, direction)]))
        minus = float(loss(*[a - eps * d for a, d in zip(args, direction)]))
        fd = (plus - minus) / (2 * eps)
        # round(xi) has zero derivative; the FD step never crosses a
        # half-integer at eps = 1e-6 on these fields, so the two agree as for
        # the global path (central-difference truncation ~1e-7 relative)
        assert abs(directional - fd) / abs(fd) < 1e-6

    def test_rejects_bad_halfwidth(self):
        I_line, xi, sigma_s, _ = self._fields(7)
        with pytest.raises(ValueError, match="halfwidth"):
            disperse_line_analytic_local(I_line, xi, sigma_s, 0)


class TestLineWindowMode:
    """RenderConfig plumbing and prior sizing for line_window_mode."""

    def test_render_config_validates_mode(self):
        RenderConfig(dispersal_method='analytic', line_window_mode='local')
        with pytest.raises(ValueError, match="line_window_mode"):
            RenderConfig(dispersal_method='analytic', line_window_mode='nearest')

    def test_render_config_pytree_round_trip(self):
        rc = RenderConfig(
            oversample=3,
            dispersal_method='analytic',
            line_window_halfwidth=17,
            line_window_mode='local',
            continuum_fills_stamp=False,
        )
        leaves, treedef = jax.tree_util.tree_flatten(rc)
        back = jax.tree_util.tree_unflatten(treedef, leaves)
        assert back == rc

    def test_local_sizing_from_priors(self, scene):
        from kl_pipe.priors import PriorDict, TruncatedNormal, Uniform
        from kl_pipe.render import (
            line_window_halfwidth_for_priors,
            local_line_window_halfwidth_for_priors,
        )
        from kl_pipe.constants import C_KMS

        _, gp, _, source = scene
        priors = PriorDict(
            {
                'z': 1.0,
                'vel.v0': Uniform(-50.0, 50.0),
                'vel.vcirc': Uniform(50.0, 300.0),
                'Halpha.dispersion': TruncatedNormal(40.0, 20.0, 5.0, 150.0),
            }
        )
        hw_local = local_line_window_halfwidth_for_priors(source, priors, gp, 3)
        sigma_s_max = LINE_LAMBDAS['Halpha'] * 2.0 * 150.0 / C_KMS / gp.dispersion * 3
        # keys6 support 3 taps + 1 rounding (the tent's was 1 + 1)
        assert hw_local == int(np.ceil(6 * sigma_s_max)) + 4
        assert (
            local_line_window_halfwidth_for_priors(
                source, priors, gp, 3, line_kernel='tent'
            )
            == int(np.ceil(6 * sigma_s_max)) + 2
        )
        # the local window only carries the profile width; the global one
        # also carries the largest centre offset, so it is wider
        assert hw_local < line_window_halfwidth_for_priors(source, priors, gp, 3)
        with pytest.raises(KeyError, match="dispersion"):
            local_line_window_halfwidth_for_priors(source, PriorDict({'z': 1.0}), gp, 3)

    def test_render_grism_local_matches_global(self, scene):
        _, gp, psf, source = scene
        rc_g = RenderConfig(oversample=3, dispersal_method='analytic')
        rc_l = dataclasses.replace(rc_g, line_window_mode='local')
        obs_g = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc_g)
        obs_l = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc_l)
        ref = np.asarray(source.render_grism(TRUE_PARS, obs_g))
        got = np.asarray(source.render_grism(TRUE_PARS, obs_l))
        assert np.abs(got - ref).max() / np.abs(ref).max() < LOCAL_IMAGE_TOL
        # jitted local render with a frozen half-width equals eager
        rc_j = dataclasses.replace(rc_l, line_window_halfwidth=12)
        obs_j = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc_j)
        eager = np.asarray(source.render_grism(TRUE_PARS, obs_j))
        jitted = np.asarray(jax.jit(lambda p: source.render_grism(p, obs_j))(TRUE_PARS))
        np.testing.assert_allclose(jitted, eager, rtol=0, atol=1e-12)
        assert obs_l.line_window_mode == 'local' and obs_g.line_window_mode == 'global'


class TestContinuumTraceKernel:
    def test_flat_kernel_total(self, scene):
        # kernel sums to the wavelength window span in nm (box integral)
        _, gp, _, _ = scene
        lam = jnp.linspace(1290.0, 1335.0, 41)
        kern, _ = continuum_trace_kernel(gp, lam, oversample=3)
        span = float(lam[-1] - lam[0])
        assert abs(kern.sum() - span) < 1e-10 * span

    def test_ramp_kernel_total(self, scene):
        # T-weighted kernel integrates to integral of T over the window
        _, gp, _, _ = scene
        lam = np.linspace(1290.0, 1335.0, 41)
        T = 1.0 + 2.0 * (lam - lam[0]) / (lam[-1] - lam[0])
        gp_T = dataclasses.replace(gp, throughput=jnp.asarray(T))
        kern, _ = continuum_trace_kernel(gp_T, jnp.asarray(lam), oversample=3)
        expected = np.trapz(T, lam)
        assert abs(kern.sum() - expected) < 1e-8 * expected

    def test_correlation_matches_bruteforce(self, scene):
        _, gp, _, _ = scene
        lam = jnp.linspace(1300.0, 1325.0, 21)
        kern, m_lo = continuum_trace_kernel(gp, lam, oversample=1)
        rng = np.random.default_rng(3)
        img = rng.uniform(size=(4, 30))
        out = np.asarray(disperse_continuum_analytic(jnp.asarray(img), kern, m_lo))
        brute = np.zeros_like(img)
        for q in range(img.shape[1]):
            for j in range(img.shape[1]):
                m = q - j - m_lo
                if 0 <= m < len(kern):
                    brute[:, q] += img[:, j] * kern[m]
        np.testing.assert_allclose(out, brute, atol=1e-12)


class TestRenderEquivalence:
    """Analytic render vs dense (n=501) slice render on the same obs."""

    def _obs(self, gp, psf, method, **kw):
        rc = RenderConfig(oversample=3, dispersal_method=method)
        return build_grism_obs(gp, z=1.0, psf=psf, render_config=rc, **kw)

    def test_full_scene(self, scene):
        _, gp, psf, source = scene
        ref = np.asarray(
            source.render_grism(TRUE_PARS, self._obs(gp, psf, 'slice', n_lambda=501))
        )
        ana = np.asarray(source.render_grism(TRUE_PARS, self._obs(gp, psf, 'analytic')))
        peak = np.abs(ref).max()
        assert np.abs(ana - ref).max() / peak < MAX_TOL_FLAT
        assert abs(ana.sum() / ref.sum() - 1.0) < FLUX_TOL

    def test_line_only(self, scene):
        _, gp, psf, source = scene
        pars = dict(TRUE_PARS)
        pars['Halpha.cont.flux_per_nm'] = 0.0
        ref = np.asarray(
            source.render_grism(pars, self._obs(gp, psf, 'slice', n_lambda=501))
        )
        ana = np.asarray(source.render_grism(pars, self._obs(gp, psf, 'analytic')))
        peak = np.abs(ref).max()
        assert np.abs(ana - ref).max() / peak < MAX_TOL_FLAT

    def test_ramp_throughput(self, scene):
        _, gp, psf, source = scene

        def with_ramp(method, **kw):
            base = self._obs(gp, psf, method, **kw)
            lam = np.asarray(base.cube_pars.lambda_grid)
            T = 1.0 + 2.0 * (lam - lam[0]) / (lam[-1] - lam[0])
            gp_T = dataclasses.replace(gp, throughput=jnp.asarray(T))
            return build_grism_obs(
                gp_T,
                z=1.0,
                psf=psf,
                render_config=base.render_config,
                n_lambda=len(lam),
            )

        ref = np.asarray(
            source.render_grism(TRUE_PARS, with_ramp('slice', n_lambda=501))
        )
        ana = np.asarray(source.render_grism(TRUE_PARS, with_ramp('analytic')))
        peak = np.abs(ref).max()
        assert np.abs(ana - ref).max() / peak < MAX_TOL_RAMP
        assert abs(ana.sum() / ref.sum() - 1.0) < FLUX_TOL

    def test_rolled_obs_matches_dense_slice(self, scene):
        # nonzero WCS roll: both paths rotate model parameters into the
        # detector frame and keep the dispersal along detector +x, so the
        # rolled equivalence must hold at the unrolled floor
        _, _, psf, source = scene
        shape = (16, 16)
        rot = 0.35
        c, s = float(np.cos(rot)), float(np.sin(rot))
        wcs = WCS(naxis=2)
        wcs.wcs.pc = np.array([[c, -s], [s, c]])
        wcs.wcs.cdelt = np.array([0.11, 0.11])
        wcs.wcs.crpix = np.array([shape[1] / 2, shape[0] / 2])
        wcs.wcs.crval = np.array([0.0, 0.0])
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.cunit = ['arcsec', 'arcsec']
        wcs.pixel_shape = (shape[1], shape[0])
        wcs.wcs.set()
        ip_rot = ImagePars(shape=shape, wcs=wcs)
        gp_rot = build_grism_pars_for_line(
            LINE_LAMBDAS['Halpha'], redshift=1.0, image_pars=ip_rot, dispersion=1.1
        )
        ref = np.asarray(
            source.render_grism(
                TRUE_PARS, self._obs(gp_rot, psf, 'slice', n_lambda=501)
            )
        )
        ana = np.asarray(
            source.render_grism(TRUE_PARS, self._obs(gp_rot, psf, 'analytic'))
        )
        peak = np.abs(ref).max()
        assert np.abs(ana - ref).max() / peak < MAX_TOL_FLAT
        assert abs(ana.sum() / ref.sum() - 1.0) < FLUX_TOL

    def test_production_slice_rule_matches_analytic(self, scene):
        """Slice pathway at its production settings (slice_width_kms=40,
        oversample=5) vs the analytic default.

        This bound is what a user of the slice pathway at production
        settings accepts relative to the exact model, and it is the
        equivalence guarantee that lets the likelihood-recovery tests run
        on the analytic path alone. Measured 2026-07-08: max 2.3e-4 of
        peak, flux agreement 1.2e-5; frozen at ~3x.
        """
        _, gp, psf, source = scene
        obs_s = build_grism_obs(
            gp,
            z=1.0,
            psf=psf,
            render_config=RenderConfig(oversample=5, dispersal_method='slice'),
            slice_width_kms=40.0,
        )
        obs_a = build_grism_obs(
            gp,
            z=1.0,
            psf=psf,
            render_config=RenderConfig(oversample=5, dispersal_method='analytic'),
        )
        ref = np.asarray(source.render_grism(TRUE_PARS, obs_s))
        ana = np.asarray(source.render_grism(TRUE_PARS, obs_a))
        peak = np.abs(ana).max()
        assert np.abs(ana - ref).max() / peak < 7e-4
        assert abs(ref.sum() / ana.sum() - 1.0) < 5e-5

    def test_jit_matches_eager_and_grad_finite(self, scene):
        _, gp, psf, source = scene
        rc = RenderConfig(
            oversample=3, dispersal_method='analytic', line_window_halfwidth=16
        )
        obs = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc)
        eager = np.asarray(source.render_grism(TRUE_PARS, obs))
        jitted = np.asarray(jax.jit(lambda p: source.render_grism(p, obs))(TRUE_PARS))
        np.testing.assert_allclose(jitted, eager, rtol=0, atol=1e-12)

        pars_j = {k: jnp.asarray(v) for k, v in TRUE_PARS.items()}
        grads = jax.grad(lambda p: jnp.sum(source.render_grism(p, obs) ** 2))(pars_j)
        assert all(np.isfinite(np.asarray(v)).all() for v in grads.values())


def _rolled_grism_obs(
    shape,
    pixel_scale,
    roll_deg,
    z,
    dispersion,
    psf,
    oversample,
    dispersal_method,
    continuum_fills_stamp,
):
    """32x32-style rolled grism obs (roll = WCS PC rotation)."""
    from kl_pipe.dispersion import GrismPars

    rot = np.deg2rad(roll_deg)
    c, s = float(np.cos(rot)), float(np.sin(rot))
    wcs = WCS(naxis=2)
    wcs.wcs.pc = np.array([[c, -s], [s, c]])
    wcs.wcs.cdelt = np.array([pixel_scale, pixel_scale])
    wcs.wcs.crpix = np.array([shape[1] / 2, shape[0] / 2])
    wcs.wcs.crval = np.array([0.0, 0.0])
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.cunit = ['arcsec', 'arcsec']
    wcs.pixel_shape = (shape[1], shape[0])
    wcs.wcs.set()
    gp = GrismPars(
        image_pars=ImagePars(shape=shape, wcs=wcs, indexing='ij'),
        dispersion=dispersion,
        lambda_ref=LINE_LAMBDAS['Halpha'] * (1.0 + z),
        dispersion_angle_detector=0.0,
    )
    rc = RenderConfig(
        oversample=oversample,
        dispersal_method=dispersal_method,
        continuum_fills_stamp=continuum_fills_stamp,
    )
    return build_grism_obs(gp, z=z, psf=psf, render_config=rc)


class TestContinuumFillsStamp:
    """RenderConfig.continuum_fills_stamp: the realistic continuum fills the
    stamp along the dispersion axis (no interior box edges), the legacy
    setting truncates it to the emission-line velocity window.

    A real slitless-grism continuum trace spans the whole bandpass (~845 px
    for Roman G150) while a 32-px stamp is a tiny window on it, so inside
    the stamp the continuum should be a smooth stripe edge-to-edge. The
    legacy behavior integrates the continuum only over the line's velocity
    window (~+/-15 px here), leaving a box that truncates inside the stamp;
    convolved with an inclined, rolled disk that box's sharp edges read as
    diagonal lines near the stamp corners.
    """

    SHAPE = (32, 32)
    PIXEL_SCALE = 0.11
    DISPERSION = 1.1
    Z = 1.0
    # inclined disk so the continuum profile has a clear major/minor axis
    PARS = {
        **{k: v for k, v in TRUE_PARS.items()},
        'cosi': 0.3,
        'theta_int': 0.0,
    }

    def _psf(self):
        return galsim.Gaussian(fwhm=0.18)

    def _continuum_only(self):
        pars = dict(self.PARS)
        pars['Halpha.flux'] = 0.0  # isolate the continuum
        return pars

    @staticmethod
    def _edge_center_ratio(image):
        # flux in the two dispersion-edge columns vs the two central columns,
        # along the (horizontal, roll=0) continuum trace
        edge = image[:, 0].sum() + image[:, -1].sum()
        center = image[:, 15].sum() + image[:, 16].sum()
        return float(edge / center)

    def test_fills_stamp_removes_interior_edges(self):
        # continuum-only, axis-aligned (roll=0): the legacy box tapers to
        # near-zero at the stamp edges; the realistic stripe reaches them.
        # Thresholds bracket measured values (2026-07-20, 32x32/os=3):
        # legacy 0.13, filled 0.75.
        psf = self._psf()
        cont = self._continuum_only()

        def render(fills, method):
            obs = _rolled_grism_obs(
                self.SHAPE,
                self.PIXEL_SCALE,
                0.0,
                self.Z,
                self.DISPERSION,
                psf,
                3,
                method,
                fills,
            )
            return np.asarray(
                SourceModel(
                    velocity_model=CenteredVelocityModel(),
                    emission_lines={
                        'Halpha': EmissionLine(
                            intensity=InclinedExponentialModel(),
                            continuum=InclinedExponentialModel(),
                        )
                    },
                ).render_grism(cont, obs)
            )

        legacy = self._edge_center_ratio(render(False, 'analytic'))
        filled = self._edge_center_ratio(render(True, 'analytic'))
        assert legacy < 0.30, f"legacy continuum should taper at edges, got {legacy}"
        assert filled > 0.55, f"filled continuum should reach edges, got {filled}"
        assert filled > 2.0 * legacy

        # both dispersal paths must agree on the filled continuum (the slice
        # path pulls the continuum out of the cube and disperses it with the
        # same closed-form kernel); the residual is the slice line term's
        # O(ds^2) discretization
        filled_slice = self._edge_center_ratio(render(True, 'slice'))
        assert abs(filled_slice - filled) < 0.05

    def test_line_term_unchanged_by_flag(self):
        # the flag touches only the continuum; a line-only render is identical
        psf = self._psf()
        pars = dict(self.PARS)
        pars['Halpha.cont.flux_per_nm'] = 0.0
        src = SourceModel(
            velocity_model=CenteredVelocityModel(),
            emission_lines={
                'Halpha': EmissionLine(
                    intensity=InclinedExponentialModel(),
                    continuum=InclinedExponentialModel(),
                )
            },
        )

        def render(fills):
            obs = _rolled_grism_obs(
                self.SHAPE,
                self.PIXEL_SCALE,
                0.0,
                self.Z,
                self.DISPERSION,
                psf,
                3,
                'analytic',
                fills,
            )
            return np.asarray(src.render_grism(pars, obs))

        np.testing.assert_allclose(render(True), render(False), rtol=0, atol=1e-12)

    def test_runtime_overhead_small(self):
        # the realistic continuum adds a spatial eval + a slightly longer
        # trace kernel; render cost must stay comparable (measured ~1.01x,
        # 2026-07-20). Generous 3x bound guards against a pathological path.
        import time

        psf = self._psf()
        src = SourceModel(
            velocity_model=CenteredVelocityModel(),
            emission_lines={
                'Halpha': EmissionLine(
                    intensity=InclinedExponentialModel(),
                    continuum=InclinedExponentialModel(),
                )
            },
        )

        def timed(fills):
            obs = _rolled_grism_obs(
                self.SHAPE,
                self.PIXEL_SCALE,
                0.0,
                self.Z,
                self.DISPERSION,
                psf,
                3,
                'analytic',
                fills,
            )
            # eager render (the analytic path sizes the line window from
            # concrete params, so it is not jitted here); relative cost is
            # what matters
            src.render_grism(self.PARS, obs).block_until_ready()
            t = time.perf_counter()
            for _ in range(10):
                src.render_grism(self.PARS, obs).block_until_ready()
            return (time.perf_counter() - t) / 10

        t_legacy = timed(False)
        t_filled = timed(True)
        assert t_filled < 3.0 * t_legacy, (
            f"filled continuum render {t_filled*1e3:.1f} ms vs legacy "
            f"{t_legacy*1e3:.1f} ms exceeds 3x"
        )

    @pytest.mark.slow
    @pytest.mark.diagnostic_plots
    def test_diagnostic_on_off_figure(self):
        """Visual on/off diagnostic across rolls, saved to
        tests/out/continuum_fills_stamp/on_off.png. Top row legacy
        (box edges), bottom row realistic (smooth stripe)."""
        import time
        import os
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from kl_pipe.utils import get_test_dir

        psf = self._psf()
        src = SourceModel(
            velocity_model=CenteredVelocityModel(),
            emission_lines={
                'Halpha': EmissionLine(
                    intensity=InclinedExponentialModel(),
                    continuum=InclinedExponentialModel(),
                )
            },
        )
        rolls = [0.0, 45.0, 90.0, 135.0]

        def render(roll, fills):
            obs = _rolled_grism_obs(
                self.SHAPE,
                self.PIXEL_SCALE,
                roll,
                self.Z,
                self.DISPERSION,
                psf,
                3,
                'analytic',
                fills,
            )
            return np.asarray(src.render_grism(self.PARS, obs))

        # timing summary for the figure title
        def mean_ms(fills):
            obs = _rolled_grism_obs(
                self.SHAPE,
                self.PIXEL_SCALE,
                0.0,
                self.Z,
                self.DISPERSION,
                psf,
                3,
                'analytic',
                fills,
            )
            src.render_grism(self.PARS, obs).block_until_ready()
            t = time.perf_counter()
            for _ in range(20):
                src.render_grism(self.PARS, obs).block_until_ready()
            return (time.perf_counter() - t) / 20 * 1e3

        t_off, t_on = mean_ms(False), mean_ms(True)

        fig, ax = plt.subplots(2, 4, figsize=(16, 8))
        for j, roll in enumerate(rolls):
            off = render(roll, False)
            on = render(roll, True)
            vmax = float(max(off.max(), on.max()))
            ax[0, j].imshow(off, origin='lower', cmap='viridis', vmax=vmax)
            ax[0, j].set_title(f'legacy (box) roll={int(roll)}')
            ax[1, j].imshow(on, origin='lower', cmap='viridis', vmax=vmax)
            ax[1, j].set_title(f'realistic (stripe) roll={int(roll)}')
        fig.suptitle(
            f'continuum_fills_stamp off/on  (render {t_off:.1f} vs {t_on:.1f} ms)'
        )
        out_dir = get_test_dir() / 'out' / 'continuum_fills_stamp'
        os.makedirs(out_dir, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_dir / 'on_off.png', dpi=100)
        plt.close(fig)
        assert (out_dir / 'on_off.png').exists()


class TestGuards:
    def test_render_config_validation(self):
        with pytest.raises(ValueError, match='dispersal_method'):
            RenderConfig(dispersal_method='magic')
        with pytest.raises(ValueError, match='line_window_halfwidth'):
            RenderConfig(line_window_halfwidth=0)
        with pytest.raises(ValueError, match='line_window_halfwidth'):
            RenderConfig(line_window_halfwidth=2.5)

    def test_per_slice_psf_rejected(self, scene):
        _, gp, psf, source = scene
        rc = RenderConfig(oversample=3, dispersal_method='analytic')
        obs = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc)
        with pytest.raises(ValueError, match='post_dispersion'):
            source.render_grism(TRUE_PARS, obs, psf_mode='per_slice')

    def test_jit_without_halfwidth_rejected(self, scene):
        _, gp, psf, source = scene
        rc = RenderConfig(oversample=3, dispersal_method='analytic')
        obs = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc)
        with pytest.raises(ValueError, match='line_window_halfwidth'):
            jax.jit(lambda p: source.render_grism(p, obs))(TRUE_PARS)

    def test_rotated_dispersion_rejected(self, scene):
        _, gp, psf, source = scene
        gp_rot = dataclasses.replace(
            gp, dispersion_angle_detector=0.3, dispersion_angle=None
        )
        rc = RenderConfig(oversample=3, dispersal_method='analytic')
        obs = build_grism_obs(gp_rot, z=1.0, psf=psf, render_config=rc)
        with pytest.raises(NotImplementedError, match='axis-aligned'):
            source.render_grism(TRUE_PARS, obs)

    @pytest.mark.parametrize(
        'disperse', [disperse_line_analytic, disperse_line_analytic_local]
    )
    def test_zero_line_width_rejected(self, disperse):
        I_line = jnp.ones((4, 8))
        sigma_s = jnp.full((4, 8), 0.5).at[1, 2].set(0.0)
        with pytest.raises(ValueError, match='sigma_s must be > 0'):
            disperse(I_line, jnp.zeros((4, 8)), sigma_s, 3)

    def test_group_path_rejected(self, scene):
        _, gp, psf, source = scene
        rc = RenderConfig(oversample=3, dispersal_method='analytic')
        obs = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc)
        with pytest.raises(NotImplementedError, match='shared-cube group'):
            source.render_grism_group(TRUE_PARS, {'roll0': obs})


class TestHalfwidthAutoSizing:
    """line_window_halfwidth sized from prior extremes in from_obs."""

    def _priors(self):
        from kl_pipe.priors import Gaussian, PriorDict, TruncatedNormal

        sampled = {
            'vel.vcirc': TruncatedNormal(200.0, 50.0, 80.0, 400.0),
            'vel.v0': Gaussian(10.0, 10.0),
            'Halpha.dispersion': TruncatedNormal(50.0, 20.0, 5.0, 150.0),
            'Halpha.flux': TruncatedNormal(100.0, 20.0, 30.0, 250.0),
        }
        fixed = {k: v for k, v in TRUE_PARS.items() if k not in sampled}
        return PriorDict({**fixed, **sampled})

    def test_formula(self, scene):
        from kl_pipe.constants import C_KMS
        from kl_pipe.render import line_window_halfwidth_for_priors

        _, gp, _, source = scene
        oversample = 3
        hw = line_window_halfwidth_for_priors(
            source, self._priors(), gp, oversample=oversample
        )
        # independent arithmetic: v_max = (|mu| + 6 sd for the Gaussian v0)
        # + vcirc upper bound; sigma_v_max = dispersion upper bound
        lam_line = LINE_LAMBDAS['Halpha'] * 2.0
        scale = oversample / gp.dispersion
        v_max = (10.0 + 6.0 * 10.0) + 400.0
        expected = (
            int(
                np.ceil(
                    abs(lam_line - gp.lambda_ref) * scale
                    + lam_line * v_max / C_KMS * scale
                    + 4.0 * lam_line * 150.0 / C_KMS * scale
                )
            )
            + 4  # keys6 support 3 + rounding 1
        )
        assert hw == expected

    def test_offset_worst_at_lower_z_endpoint(self, scene):
        # lambda_ref redward of the line at z_max: the offset peaks at z_min
        from kl_pipe.constants import C_KMS
        from kl_pipe.priors import PriorDict, Uniform
        from kl_pipe.render import line_window_halfwidth_for_priors

        _, gp, _, source = scene
        oversample = 3
        z_lo, z_hi = 0.5, 1.0
        lam_lo = LINE_LAMBDAS['Halpha'] * (1.0 + z_lo)
        lam_hi = LINE_LAMBDAS['Halpha'] * (1.0 + z_hi)
        gp_red = dataclasses.replace(gp, lambda_ref=lam_hi + 5.0)
        priors = self._priors()
        priors = PriorDict({**priors._param_spec, 'z': Uniform(z_lo, z_hi)})
        hw = line_window_halfwidth_for_priors(
            source, priors, gp_red, oversample=oversample
        )
        scale = oversample / gp_red.dispersion
        v_max = (10.0 + 6.0 * 10.0) + 400.0
        expected = (
            int(
                np.ceil(
                    abs(lam_lo - gp_red.lambda_ref) * scale
                    + lam_hi * v_max / C_KMS * scale
                    + 4.0 * lam_hi * 150.0 / C_KMS * scale
                )
            )
            + 4  # keys6 support 3 + rounding 1
        )
        assert hw == expected

    def test_from_obs_fills_halfwidth(self, scene):
        # analytic rc without halfwidth: from_obs sizes it from priors, so
        # the jitted likelihood traces (raises ValueError without the fill)
        from kl_pipe.sampling import InferenceTask

        _, gp, psf, source = scene
        rc = RenderConfig(oversample=3, dispersal_method='analytic')
        clean = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc)
        data = source.render_grism(TRUE_PARS, clean)
        obs = build_grism_obs(
            gp, z=1.0, psf=psf, render_config=rc, data=data, variance=1.0
        )
        priors = self._priors()
        task = InferenceTask.from_obs(source, priors, grism_obs={'r0': obs})
        theta = jnp.asarray([TRUE_PARS[n] for n in priors.sampled_names])
        assert np.isfinite(float(task.log_likelihood(theta)))

    def test_checked_obs_has_expected_halfwidth(self, scene):
        from kl_pipe.render import line_window_halfwidth_for_priors
        from kl_pipe.sampling.task import _check_source_priors_fit_obs

        _, gp, psf, source = scene
        priors = self._priors()
        rc = RenderConfig(oversample=3, dispersal_method='analytic')
        obs = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc)
        checked = _check_source_priors_fit_obs(source, priors, obs)
        expected = line_window_halfwidth_for_priors(source, priors, gp, oversample=3)
        assert checked.line_window_halfwidth == expected

    def test_explicit_halfwidth_respected(self, scene):
        from kl_pipe.sampling.task import _check_source_priors_fit_obs

        _, gp, psf, source = scene
        rc = RenderConfig(
            oversample=3, dispersal_method='analytic', line_window_halfwidth=16
        )
        obs = build_grism_obs(gp, z=1.0, psf=psf, render_config=rc)
        checked = _check_source_priors_fit_obs(source, self._priors(), obs)
        assert checked.line_window_halfwidth == 16

    def test_lognormal_vcirc_tail_in_linear_units(self, scene):
        # LogNormal mu/sigma are log-space: the vcirc term of v_max must be
        # exp(mu + 6 sigma), not mu + 6 sigma read as km/s (which undersizes
        # the window by ~two orders of magnitude)
        from kl_pipe.constants import C_KMS
        from kl_pipe.priors import LogNormal, PriorDict
        from kl_pipe.render import line_window_halfwidth_for_priors

        _, gp, _, source = scene
        oversample = 3
        mu, sigma = np.log(140.0), 0.2
        spec = dict(self._priors()._param_spec)
        spec['vel.vcirc'] = LogNormal(mu, sigma)
        hw = line_window_halfwidth_for_priors(
            source, PriorDict(spec), gp, oversample=oversample
        )
        lam_line = LINE_LAMBDAS['Halpha'] * 2.0
        scale = oversample / gp.dispersion
        v_max = (10.0 + 6.0 * 10.0) + np.exp(mu + 6.0 * sigma)
        expected = (
            int(
                np.ceil(
                    abs(lam_line - gp.lambda_ref) * scale
                    + lam_line * v_max / C_KMS * scale
                    + 4.0 * lam_line * 150.0 / C_KMS * scale
                )
            )
            + 4  # keys6 support 3 + rounding 1
        )
        assert hw == expected

    def test_unknown_unbounded_prior_raises(self, scene):
        # any unbounded prior type without an explicit tail rule must raise
        # instead of guessing linear-Gaussian semantics
        from kl_pipe.priors import Prior, PriorDict
        from kl_pipe.render import line_window_halfwidth_for_priors

        class HalfCauchyStub(Prior):
            def sample(self, key, n_samples=1):
                raise NotImplementedError

            def log_prob(self, x):
                raise NotImplementedError

            @property
            def bounds(self):
                return (0.0, None)

        _, gp, _, source = scene
        spec = dict(self._priors()._param_spec)
        spec['vel.vcirc'] = HalfCauchyStub()
        with pytest.raises(TypeError, match='HalfCauchyStub'):
            line_window_halfwidth_for_priors(source, PriorDict(spec), gp, oversample=3)

    def test_missing_dispersion_prior_raises(self, scene):
        from kl_pipe.priors import PriorDict
        from kl_pipe.render import line_window_halfwidth_for_priors

        _, gp, _, source = scene
        pruned = {
            k: v
            for k, v in self._priors()._param_spec.items()
            if k != 'Halpha.dispersion'
        }
        with pytest.raises(KeyError, match='Halpha.dispersion'):
            line_window_halfwidth_for_priors(
                source, PriorDict(pruned), gp, oversample=3
            )


@pytest.mark.slow
@pytest.mark.diagnostic_plots
def test_diagnostic_analytic_slice_figure(scene):
    """Render the composite analytic-vs-slice diagnostic figure.

    Writes tests/out/analytic_dispersal/analytic_vs_slice.png: slice
    convergence toward the analytic image, error-map morphology, the
    line-dispersion error bar vs slice count, and gradient cost vs
    accuracy. Assertions here are light sanity checks on the figure's
    inputs; the strict accuracy gates live in TestRenderEquivalence and
    the likelihood-slice tier.
    """
    import time

    from kl_pipe.diagnostics.grism import plot_analytic_slice_comparison
    from kl_pipe.utils import get_test_dir

    _, gp, psf, source = scene
    snr = 1000.0

    def make_obs(method, n_lambda=None):
        rc = RenderConfig(
            oversample=5,
            dispersal_method=method,
            line_window_halfwidth=25 if method == 'analytic' else None,
        )
        return build_grism_obs(gp, z=1.0, psf=psf, render_config=rc, n_lambda=n_lambda)

    obs_ana = make_obs('analytic')
    img_ana = np.asarray(source.render_grism(TRUE_PARS, obs_ana))
    peak = np.abs(img_ana).max()

    convergence = {}
    diff_maps = {}
    for n in (25, 51, 101, 151, 201, 401, 801):
        img = np.asarray(source.render_grism(TRUE_PARS, make_obs('slice', n)))
        convergence[n] = float(np.abs(img - img_ana).max() / peak)
        if n in (25, 151, 401):
            diff_maps[n] = img - img_ana

    # dispersion error bar from the whitened model derivative (all other
    # parameters at truth), at the matched-filter noise convention
    def sigma_dispersion(obs):
        clean = np.asarray(source.render_grism(TRUE_PARS, obs))
        var = float((clean**2).sum()) / snr**2

        def f(d):
            pars = dict(TRUE_PARS)
            pars['Halpha.dispersion'] = d
            return source.render_grism(pars, obs)

        _, J = jax.jvp(f, (jnp.asarray(50.0),), (jnp.asarray(1.0),))
        fisher = float((np.asarray(J) ** 2).sum()) / var
        return 1.0 / np.sqrt(fisher)

    sigma_slice = {n: sigma_dispersion(make_obs('slice', n)) for n in (25, 151, 401)}
    sigma_ana = sigma_dispersion(obs_ana)

    # indicative gradient timings (this machine, min of 3); ratios are the
    # meaningful quantity
    def grad_ms(obs):
        fn = jax.jit(
            jax.grad(
                lambda d: jnp.sum(
                    source.render_grism({**TRUE_PARS, 'Halpha.dispersion': d}, obs) ** 2
                )
            )
        )
        jax.block_until_ready(fn(jnp.asarray(50.0)))  # compile
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(jnp.asarray(50.0)))
            times.append(time.perf_counter() - t0)
        return min(times) * 1e3

    timings = {
        'slice $N_\\lambda$=25': (grad_ms(make_obs('slice', 25)), convergence[25]),
        'slice $N_\\lambda$=151': (grad_ms(make_obs('slice', 151)), convergence[151]),
        'analytic': (grad_ms(obs_ana), min(convergence.values())),
    }

    out = plot_analytic_slice_comparison(
        get_test_dir() / 'out' / 'analytic_dispersal' / 'analytic_vs_slice.png',
        convergence,
        img_ana,
        diff_maps,
        sigma_slice,
        sigma_ana,
        timings_ms=timings,
        scene_note=(
            'Scene: 16x16 @ 0.11"/px, oversample 5,\n'
            'Halpha + flat continuum at z=1,\n'
            'PSF FWHM 0.18", dispersion 1.1 nm/px\n\n'
            'Error bars: grism-only, matched-filter\n'
            'SNR=1000 convention\n\n'
            'Timings: this machine, min of 3;\n'
            'ratios are the meaningful quantity'
        ),
    )
    assert out.exists()

    # sanity: convergence is monotone with no plateau at the dense end,
    # and the dense-slice error bar agrees with the analytic one
    ns = sorted(convergence)
    errs = [convergence[n] for n in ns]
    assert all(a > b for a, b in zip(errs, errs[1:]))
    assert errs[-1] < 1e-4
    assert abs(sigma_slice[401] / sigma_ana - 1.0) < 0.15


@pytest.mark.slow
@pytest.mark.diagnostic_plots
def test_diagnostic_slice_convergence_by_kernel(scene):
    """Slice path vs analytic path over the number of slices, keys6 and tent.

    Writes tests/out/analytic_dispersal/slice_convergence_by_kernel.png. Each
    kernel's slice render is compared with the analytic deposit on the SAME
    kernel (the analytic deposit is the n_lambda -> infinity limit of the
    shift-and-add), so both curves must fall monotonically with no plateau.
    """
    from kl_pipe.diagnostics.grism import plot_slice_convergence_by_kernel
    from kl_pipe.utils import get_test_dir

    _, gp, psf, source = scene
    ns = (25, 51, 101, 201, 401, 801, 1601)
    convergence = {}
    for kern in ('keys6', 'tent'):

        def make_obs(method, n_lambda=None, kern=kern):
            rc = RenderConfig(
                oversample=3,
                dispersal_method=method,
                line_window_halfwidth=30 if method == 'analytic' else None,
                line_kernel=kern,
            )
            return build_grism_obs(
                gp, z=1.0, psf=psf, render_config=rc, n_lambda=n_lambda
            )

        img_ana = np.asarray(source.render_grism(TRUE_PARS, make_obs('analytic')))
        peak = np.abs(img_ana).max()
        convergence[kern] = {
            n: float(
                np.abs(
                    np.asarray(source.render_grism(TRUE_PARS, make_obs('slice', n)))
                    - img_ana
                ).max()
                / peak
            )
            for n in ns
        }
    out = plot_slice_convergence_by_kernel(
        get_test_dir()
        / 'out'
        / 'analytic_dispersal'
        / 'slice_convergence_by_kernel.png',
        convergence,
        guide_anchor_n=801,
        scene_note=(
            'Scene: 16x16 @ 0.11"/px, oversample 3, Halpha + flat\n'
            'continuum at z=1, PSF FWHM 0.18", 1.1 nm/px; each\n'
            'slice render vs the analytic deposit on its own kernel'
        ),
    )
    assert out.exists()
    for kern, conv in convergence.items():
        errs = [conv[n] for n in ns]
        assert all(a > b for a, b in zip(errs, errs[1:])), (kern, errs)
