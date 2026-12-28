# KL Roman Pipeline — AI Agent Instructions

## Science Requirements & Goals

JAX-based kinematic lensing pipeline for Roman Space Telescope weak lensing of rotating galaxies. Joint velocity-intensity fitting breaks the intrinsic-shape/lensing degeneracy, achieving ~10x lower shape noise than photometric WL. Models velocity fields and intensity maps through 5-plane coordinate transformations for gradient-based Bayesian inference. Designed for millions of galaxy fits via fast samplers.

## Scientific Principles

- **Hypotheses before implementation**: know what you expect before writing code
- **Test every feature**; never weaken tests to pass
- **Document negative results** — a well-documented dead end saves future effort
- **Reproducibility is non-negotiable** — every result traceable to code version, environment, data state, and configuration
- Before adding a new model or profile, write a GalSim/analytic comparison test defining expected accuracy before writing the implementation

## Architecture

### Module Map

```
kl_pipe/
├── source.py          # SourceModel: velocity + broadband + emission-line components, dotted-key routing, render_* methods
├── model.py           # Model ABCs: Model, VelocityModel, IntensityModel; ContinuumModel
├── velocity.py        # CenteredVelocityModel, OffsetVelocityModel, factory
├── intensity.py       # Inclined{Exponential,Spergel,DeVaucouleurs,Sersic}Model, CompositeIntensityModel, BulgeDiskModel, factory
├── lines.py           # EmissionLine, LINE_LAMBDAS rest-wavelength registry
├── observation.py     # ImageObs, VelocityObs, GrismObs + build_*_obs factories
├── likelihood.py      # JAX log-likelihoods; create_jitted_likelihood_from_obs
├── transformation.py  # 5-plane coordinate transforms (obs→cen→source→gal→disk)
├── coordinates.py     # Celestial/detector frame: WCS rotation, shear/position rotation
├── parameters.py      # ImagePars (grid shape, pixel scale, WCS)
├── priors.py          # Prior ABC, Uniform, CircularUniform, Gaussian, LogUniform, TruncatedNormal(Mixture), (Truncated/Conditional)LogNormal, PriorDict
├── psf.py             # PSF convolution: FFT pipeline, PSFData, oversampled rendering
├── spectral.py        # CubePars: datacube grid (x, y, λ); cube assembly is SourceModel.build_cube
├── dispersion.py      # GrismPars, 3D→2D dispersion (disperse_cube, precomputed operators)
├── grism.py           # Post-dispersion detector-stage helpers (pixel response, SB→flux/pixel)
├── pixel.py           # Pixel response: PixelResponse ABC, BoxPixel (sinc FT)
├── render.py          # RenderConfig: k-space grid sizing (oversample, pad_factor, maxk/stepk)
├── synthetic.py       # Independent synthetic data generators (NOT using model.py)
├── noise.py           # SNR-based noise + matched-filter compactness (detection math)
├── photometry.py      # Unit conversions: AB mag<->uJy, f_nu->f_lambda, depth->flux limit, power-law SED interpolation
├── optimization.py    # multi_start_minimize (gradient-based optimizer wrapper)
├── constants.py       # Physical constants in pipeline units (e.g. C_KMS)
├── profiling.py       # Opt-in instrumentation (active only when KLPIPE_PROFILE_DIR is set)
├── _precision.py      # JAX float precision switch (KLPIPE_FP32)
├── _devices.py        # JAX host-device count configuration
├── utils.py           # Grid builders, path getters
├── plotting.py        # Velocity/intensity map visualization
├── surveys/           # Published survey parameters, one module per survey
│   └── roman.py       # HLWAS medium depths, line limits, band wavelengths, depth-referenced SNR helpers
├── diagnostics/       # Diagnostic plotting subpackage
│   ├── imaging.py     # Parameter recovery plots, joint Nsigma, data comparison panels
│   ├── datacube.py    # Datacube diagnostic plots
│   ├── grism.py       # Grism diagnostic plots
│   └── posterior_slices.py # Posterior-surface slices of a saved ensemble fit
├── sampling/          # MCMC infrastructure (see sampling/README.md)
│   ├── base.py        # Sampler ABC, SamplerResult dataclass
│   ├── configs.py     # Config dataclasses per sampler type, YAML loader
│   ├── task.py        # InferenceTask: source + likelihood + priors + observations
│   ├── factory.py     # build_sampler() registry pattern
│   ├── initialization.py # Optimizer starts, find_map, Laplace metric, chain_inits
│   ├── transforms.py  # UnconstrainingTransform: bounded supports → unconstrained coords
│   ├── emcee.py       # Ensemble MCMC (gradient-free)
│   ├── nautilus.py    # Neural nested sampling (provides evidence)
│   ├── blackjax.py    # JAX-native HMC/NUTS (known issues w/ joint models)
│   ├── numpyro.py     # NUTS; Laplace-preconditioned unconstrained coords in production — RECOMMENDED
│   ├── ultranest.py   # Placeholder — NOT IMPLEMENTED
│   └── diagnostics.py # Trace, corner, recovery, convergence plots
├── ensemble/          # Internal: spec-driven multi-galaxy fit campaigns (see ensemble/README.md)
│   └── catalogs/      # Catalog adapters (COSMOS25, Flagship2)
└── tng/               # TNG50 mock data (see tng/README.md)
    ├── loaders.py     # TNG50MockData: load gas/stellar/subhalo data (data/tng50/)
    ├── data_vectors.py # 3D particle→2D map rendering, Rodrigues rotations
    └── tng_dust.py    # Numba kernels for dust attenuation and SPH projection
```

### 5-Plane Coordinate System (Critical)

All model evaluation happens in the `disk` plane (face-on). Transformations in `transformation.py`:

```
obs → cen    (remove centroid x0, y0)
cen → source (remove lensing shear g1, g2)
source → gal (rotate by position angle theta_int)
gal → disk   (deproject by inclination cosi)
```

**Never evaluate models directly in obs coordinates.** Use `Model.__call__(theta, plane, X, Y)` which handles transforms automatically.

### Model Hierarchy

```
Model (ABC)
├── VelocityModel → evaluate_circular_velocity() → LOS projection
│   ├── CenteredVelocityModel
│   └── OffsetVelocityModel
└── IntensityModel → evaluate_in_disk_plane() + render_image() (k-space FFT)
    ├── InclinedExponentialModel      (n=1 analytic, default)
    ├── InclinedSpergelModel          (Spergel profile, adds nu param)
    ├── InclinedDeVaucouleursModel    (fixed nu=-0.6, Sersic n=4)
    ├── InclinedSersicModel           (Miller & Pasha emulator; hlr + h_over_hlr, adds n_sersic)
    └── CompositeIntensityModel       (sum of components with total flux + fractions)
        └── BulgeDiskModel            (exponential disk + Sersic bulge)
```

### SourceModel

`SourceModel` (`source.py`) is the object passed to inference. It holds any subset of three slots:

- `velocity_model`: one `VelocityModel` (parameters keyed `vel.<name>`)
- `broadband_models`: `{band: IntensityModel}` (keys like `F158.flux`)
- `emission_lines`: `{line: EmissionLine}` from `lines.py` (keys like `Halpha.flux`)

Parameters are a flat dotted-key dict. Each component resolves `<prefix>.<name>` first, then bare `<name>` (shared geometry: `cosi`, `theta_int`, `g1`, `g2`). Band and line keys must be disjoint. Render methods: `render_broadband`, `render_grism`, `render_grism_group`, `render_velocity`, `build_cube`.

Key-routing rules, observation types, and the checklist for adding an observation type: `docs/models.md`.

All models are **stateless pure functions**: parameters passed as `theta` array, never stored as instance attributes. `PARAMETER_NAMES` class tuple defines canonical ordering; enforced at subclass creation via `__init_subclass__`. Models carry no PSF or instrument state — that lives in observation objects (`ImageObs`, `VelocityObs`, `GrismObs`) from `observation.py`.

Intensity models provide `maxk(params)` and `stepk(params)` for adaptive grid sizing: `maxk` returns the wavenumber where the bare profile FT drops below threshold; `stepk` returns the minimum k-spacing to avoid flux folding. These are used by `InferenceTask` to validate grid adequacy at construction time.

### Pixel Response

Pixel integration is handled in k-space by multiplying the profile FT by a `PixelResponse` object's FT. `BoxPixel(pixel_scale)` implements the standard square top-hat pixel (FT = 2D sinc). Lives on `ImageObs`; `build_image_obs` constructs `BoxPixel` by default. Pass `pixel_response=None` to disable (for testing or point-sampled comparisons). Defined in `kl_pipe/pixel.py`.

For k-space intensity models: the rendering chain is `profile_FT × pixel_FT × PSF_FT` in one FFT pass. For velocity models: pixel integration uses spatial oversampling (sinc can't apply to flux-weighted ratio). The real-space PSF fallback path does NOT apply pixel_response (PSF kernel already includes pixel via `drawImage`).

### RenderConfig

`RenderConfig` in `kl_pipe/render.py` controls k-space FFT grid sizing: `oversample`, `pad_factor`, `folding_threshold`, `maxk_threshold`. Two regimes:

- **Standalone**: `render_image(theta, image_pars=ip)` auto-computes `RenderConfig` from theta via `model.maxk(params)` / `model.stepk(params)`. Grid adapts per call.
- **Inference**: `RenderConfig.for_priors(model, priors, pixel_scale, ...)` computes worst-case from prior bounds. Frozen into `InferenceTask`'s likelihood closure. JIT-compatible.

`maxk` depends on both `rscale` (or `hlr`) and `cosi` — inclination compresses the FT along ky, extending it by 1/cosi. When `pixel_response` is present, the effective maxk is computed from the combined product `profile_FT × sinc`, not individual maxks — sinc attenuation significantly reduces the needed grid size.

**Trade-off**: narrower cosi prior → smaller worst-case maxk → smaller grid → faster inference. The `maxk_threshold` parameter controls the aliasing budget (default 1e-3).

**Grism dispersion-axis kernel**: `RenderConfig.line_kernel` = `'keys6'` (default; Keys 6-point cubic, adds no line broadening) or `'tent'` (linear interpolation, adds (fine px)²/6 along λ only — biases σ_v and acts as a shear-like blur; kept to reproduce pre-2026-12-11 runs). Used by the analytic line deposit, the continuum trace kernel and the slice path. Ensemble specs: `model.render.line_kernel`; run dirs without it rebuild with `'tent'`. Derivation: `docs/derivations/analytic_line_dispersal.md` §14.

### Factory Pattern

Three registries with case-insensitive `build_*()` functions:
- `build_velocity_model(name)` — 'centered', 'offset', 'default'
- `build_intensity_model(name)` — 'default', 'inclined_exp', 'inclined_spergel', 'spergel', 'de_vaucouleurs', 'inclined_sersic', 'sersic', 'bulge_disk'
- `build_sampler(name, task, config)` — 'emcee', 'nautilus', 'blackjax', 'numpyro', 'ultranest'; aliases 'nuts' and 'hmc' → numpyro

All raise `ValueError` on unknown names.

---

## Code Style & Formatting

- **Black**: `--skip-string-normalization`, default line-length 88
- **Docstrings**: NumPy style, capitalized sentences
- **Inline comments**: lowercase single-sentence (e.g., `# merge catalogs from tiles`)
- **Type hints** whenever possible; use `TYPE_CHECKING` for circular imports
- **Import order**: stdlib → numpy/jax/scipy → local (`from kl_pipe.X import Y`)

### Naming Conventions

| Pattern | Meaning | Examples |
|---------|---------|---------|
| `theta` | JAX array of params in `PARAMETER_NAMES` order | `theta`, `theta_vel` |
| `pars` | Dict of named parameters | `true_pars`, `meta_pars` |
| `PARAMETER_NAMES` | Class tuple defining canonical ordering | — |
| `vel.<param>` | Velocity model parameter (dotted SourceModel key) | `vel.rscale`, `vel.x0` |
| `<band>.<param>` / `<line>.<param>` | Intensity component parameter (dotted SourceModel key) | `F087.rscale`, `Halpha.x0` |
| No prefix | Shared geometric parameter (top-level) | `cosi`, `theta_int`, `g1`, `g2` |
| Class `PARAMETER_NAMES` | Bare names (no `vel_`/`int_` prefix) | `rscale`, `x0`, `flux`, `h_over_r` |
| `X, Y` | 2D coordinate grids | From `build_map_grid_from_image_pars()` |

### Physical Units

| Quantity | Unit | Convention |
|----------|------|-----------|
| Coordinates | arcsec | From `ImagePars.pixel_scale` |
| Velocities | km/s | LOS or circular |
| Position angle | radians | From +x (Cartesian), [0, 2pi) |
| Inclination | `cosi = cos(i)` | 0=edge-on, 1=face-on |
| Shear | dimensionless | `g1`, `g2`; \|g\| < 1 |
| Flux | integrated (not surface brightness) | `I0 = flux / (2*pi*r_scale^2)`; ensemble catalog mode: bands in uJy, line in 1e-17 erg/s/cm² (see docs/units_and_conventions.md) |
| Wavenumber (k) | rad/arcsec | `maxk`, `stepk`, k-space grids |
| `folding_threshold` | dimensionless | fraction of flux allowed to alias (default 5e-3) |
| Render output | flux/pixel | `render_image`, `render_grism`, `render_unconvolved`, scipy synthetic backend; matches GalSim `drawImage` |
| Analytic profile eval | surface brightness | `__call__`, `evaluate_in_disk_plane` — continuous-coord eval; multiply by `pixel_scale**2` for flux/pixel |
| Cube assembly intermediate | SB per arcsec² per nm | `build_cube` — intermediate; observable wrappers convert to flux/pixel before output |
| Dispersed image intermediate | SB per arcsec² | `disperse_cube` output; final `render_grism` multiplies by `coarse_ps²` to convert to flux/pixel |
| Noise gain | photons-per-(flux/pixel) | `noise.py:add_intensity_noise` Poisson scaling |

**Always perform dimensional sanity checks** on numerical quantities before finalizing code.

**Full render-method units:** see `docs/units_and_conventions.md` for the tracked reference covering every `render_*` method's units, intermediate representations, and the SB↔flux/pixel conversion shorthand.

---

## JAX Patterns (Enforce Strictly)

1. **`jax.numpy` in all model/likelihood code:**
   ```python
   import jax.numpy as jnp  # YES — model/likelihood code
   import numpy as np       # ONLY for test/synthetic data generation
   ```

2. **JIT via partial application** (freeze static args, trace only theta):
   ```python
   log_like = jax.jit(partial(_log_likelihood_velocity_source,
                               source=source, obs=obs_vel,
                               sampled_names=names, fixed_pars=fixed))
   ```

3. **No Python conditionals on traced values** — use `jnp.where()`:
   ```python
   # WRONG: if plane == 'disk': return I_disk
   return jnp.where(condition, I_disk, I_disk / cosi)
   ```

4. **Array mutation** via `.at[].set()` (not in-place assignment)

5. **Meshgrid indexing**: always `indexing='ij'` in JAX (JAX defaults to 'xy')

6. **PRNG**: functional `jax.random.PRNGKey()` + key splitting, no global state

7. **Prior log_prob must be JIT-compatible**: return `-jnp.inf` for out-of-bounds via `jnp.where()`, never `raise`

---

## Defensive Coding Practices

**No silent fallbacks. Fail fast and explicitly.**

- **Always raise explicit errors** with clear messages for unexpected conditions
- **NEVER return plausible-looking placeholder values** that could silently corrupt scientific results
- **NEVER silently return NaN/None** — these propagate through calculations and hide bugs
- **Validate inputs in `__post_init__`** and constructors (types, bounds, shapes)
- **`NotImplementedError`** for abstract methods and unfinished stubs
- **`KeyError`/`ValueError`** for invalid parameter names or model lookups
- **Exception**: inside JIT-traced code, use `jnp.where(..., value, -jnp.inf)` instead of raising (JAX requirement)

```python
# GOOD: loud error
if self.high <= self.low:
    raise ValueError(f"high ({self.high}) must be > low ({self.low})")

# GOOD: JIT-safe prior boundary
return jnp.where(in_bounds, -log_width, -jnp.inf)

# BAD: silent fallback
return 0.0  # could silently corrupt a likelihood calculation
```

---

## Testing Philosophy & Hierarchy

### Test Tiers (strict → loose)

1. **Likelihood Slicing** (`test_likelihood_slices.py`) — brute-force grid search per parameter. Validates forward model correctness. **Failures here = model bug.** Two designs coexist during migration:
   - **Three-gate (target design; joint phot+grism test already converted)**: slices run on *noise-free* data. Gate 1: recovery within tight per-parameter accuracy budgets (10x the measured recovery error on the frozen scene, floored at 1e-5 of the scan half-range, rounded up to 1 significant figure). Gate 2: each slice's curvature-implied 1-sigma error bar within ±20% of a frozen reference (guards constraining power; catches both information loss and fake precision). Fully deterministic — no seed can pass or fail anything. Noise wiring is covered separately by `test_noise_calibration.py` (chi²-per-point at truth through the full likelihood).
   - **Legacy (unconverted tests)**: single noisy draw vs SNR-based tolerances (0.1–5%). Known caveat: tolerances below the physical noise floor pass only via the pinned seed; convert rather than tune.

2. **Optimizer Recovery** (`test_optimizer_recovery.py`) — gradient-based `scipy.optimize` on a pinned noisy draw. Every sampled parameter bounded by `bias + k*sigma`: sigma = frozen marginal noise floor measured from the likelihood curvature at truth on the model's own noiseless render with uniform priors folded in as equal-variance Gaussians (`_OPT_SIGMAS`, regenerate via `KLPIPE_TEST_MEASURE=1`); k = one suite-wide constant from a declared 1% false-alarm budget over the module's bounded checks (`suite_false_alarm_k`); bias = frozen allowance only where an independent renderer (GalSim) disagrees above the noise floor. Degenerate directions carry honest prior-scale floors; `vcirc*sin(i)` product checks carry the physics there; exactly-flat directions are pinned by flatness asserts.

3. **Sampling Diagnostics** (`test_sampling_diagnostics.py`, `test_numpyro.py`, `test_blackjax.py`) — full MCMC with corner plots, traces, convergence checks (R-hat < 1.01, ESS > 400).

4. **TNG Diagnostics** (`test_tng_data_vectors.py`, `test_tng_sampling_diagnostics.py`) — 3D rotation validation, gridding, gas-stellar offset, flux conservation. 11 plot types + CSV quantitative diagnostics.

5. **Grism/Datacube** (`test_datacube.py`, `test_grism_core.py`, `test_cube_psf.py`) — datacube assembly, grism dispersion, spectral PSF convolution.

6. **Grism Validation** (`test_grism_validation.py`) — cross-code comparison against geko reference implementation. Requires `make setup-validation-env` + `make render-validation-*`.

### Pytest Markers

| Marker | Meaning | Run with |
|--------|---------|----------|
| `tng50` | Requires TNG50 data from CyVerse | `pytest -m tng50` |
| `tng_diagnostics` | Slow TNG diagnostic plots | `pytest -m tng_diagnostics` |
| `slow` | Significant runtime | `pytest -m slow` |
| `diagnostic_plots` | Diagnostic-figure tests (also marked `slow`) | `pytest -m diagnostic_plots` |
| `grism_validation` | Cross-code grism validation (requires reference data) | `make test-grism-validation` |
| `galsim_reference` | Cross-check against the GalSim-chromatic reference render (self-contained) | `make test-galsim-reference` |
| `cosmohub` | Requires downloaded CosmoHub/Q1 catalog data | `make test-cosmohub` |
| `roman_ensemble` | Roman ensemble-campaign tests (ensemble machinery, catalog adapters, prior provenance, Roman PSF, shear calibration); excluded from `make test` | `make test-roman-ensemble` |

### Key Test Patterns

- **`TestConfig`** in `tests/test_utils.py` — central tolerance configuration for legacy noisy tests (SNR-dependent tolerances + parameter scaling). Converted three-gate tests instead carry per-test budget/reference tables with provenance comments. **Never hardcode a tolerance without provenance.**
- **Module-scope fixtures** for expensive setup (grids, synthetic data)
- **SNR parametrization**: `@pytest.mark.parametrize("snr", [1000, 50, 10])`
- **Dual pass criteria**: parameter passes if EITHER relative OR absolute error within tolerance
- **Degenerate products**: test `vcirc*sin(i)` instead of `vcirc` and `cosi` independently
- **Diagnostic plots** saved to `tests/out/<test_name>/` (gitignored)
- **Output redirection**: `redirect_sampler_output()` captures sampler stdout to log files

### Tolerance Rules

- **Never loosen likelihood slice tolerances** — they validate model correctness
- **Every hard-coded bound needs stated provenance**: what was measured, when, on what scene, and the rule that turned the measurement into the bound (e.g. "10x measured, rounded up"). A number without provenance is a bug.
- **Noise-floor honesty**: never bound a noisy-data recovery below the noise floor the likelihood curvature implies — such a test passes only by seed luck. Bounds on noisy quantities are k·sigma with sigma measured and k derived from a stated suite-level false-alarm budget (not an ad hoc constant).
- **Frozen references** (curvature sigmas, GalSim floors) are updated only deliberately, with the reason recorded next to the value
- **Optimizer bounds are derived, not tuned**: recount `_N_BOUNDED_CHECKS` instead of adjusting k; re-measure sigma tables instead of widening bounds
- **Parameter-specific scaling must reflect physics**, not just make tests pass
- **Document and loudly flag** any tolerance changes in PRs

### Adding Tests for New Models

1. Unit tests in `test_velocity.py`, `test_intensity.py`, or a dedicated `test_intensity_<name>.py`
2. Likelihood slice tests in `test_likelihood_slices.py`
3. Optimizer recovery tests in `test_optimizer_recovery.py`
4. Update `TestConfig` with model-specific tolerances if needed
5. Add parameter to `absolute_tolerance_floor` if it can be near zero

---

## Sampling Infrastructure

### Recommended Sampler: NumPyro

Use `numpyro` for production. Two coordinate paths: with `precondition='laplace'` (the ensemble production setting) sampling runs in `UnconstrainingTransform` coordinates with the MAP-Hessian Laplace metric as the initial dense mass matrix (re-adapted during warmup when `adapt_mass=True`); without preconditioning it samples flat latent z-scores of the same unconstrained coordinates (prior mean/std in those coordinates) with dense mass adaptation; the latent sites must stay flat (a proper `Normal(0,1)` there would multiply in an extra prior). Both handle the multi-scale gradients (intensity ~10^4x larger than velocity).

| Sampler | Gradients | Evidence | Multi-chain | Status |
|---------|-----------|----------|-------------|--------|
| emcee | No | No | No | Stable — exploration |
| nautilus | No | Yes | No | Stable — model comparison |
| **numpyro** | **Yes** | **No** | **Yes** | **RECOMMENDED** |
| blackjax | Yes | No | No | Known issues w/ joint models |
| ultranest | No | Yes | No | NOT IMPLEMENTED |

### InferenceTask

Bundles source + likelihood + priors + observations. Single factory:

```python
InferenceTask.from_obs(
    source, priors, *,
    image_obs={band: ImageObs},      # keys must be in source.broadband_models
    grism_obs={key: GrismObs},       # requires emission_lines + velocity_model
    velocity_obs=VelocityObs,        # requires velocity_model
    ...                              # spectral/PSF/cube modes, render config
)
```

At least one observation is required; the likelihood sums over all supplied observations.

### PriorDict

Separates sampled (Prior objects) vs fixed (numeric) params. Sampled names sorted alphabetically = canonical theta ordering.

```python
priors = PriorDict({
    'vel.vcirc': Uniform(100, 300), # sampled
    'cosi': TruncatedNormal(...),   # sampled
    'vel.v0': 10.0,                 # fixed
})
```

---

## TNG50 Module

### Key Concepts

- **16 galaxies** (upstream gold set 2026-07-06; 294869 dropped): SubhaloIDs 184941, 229935, 485056, 490815, 507293, 520311, 554798, 561676, 574615, 583256, 595887, 627128, 636848, 657568, 687075, 715911 (`TNG50MockData`; ~2.4 GB in `data/tng50/` via `make download-cyverse-data`)
- **3D rotations** via Rodrigues formula (NOT 2D projections) — preserves disk thickness
- **Gas-stellar offset**: disk axes follow Pranjal's recommendations (stellar: innermost 70% of stars, r-band weighted; gas: innermost 10% of gas, SFR-weighted, i.e. the Halpha-emitting gas). Gas and stellar disks then agree to ~2-3 deg median (>30 deg in 1.3% of the 919-galaxy spiral sample); an all-particle mass-weighted gas axis (used before 2026-10-21) differs by ~30 deg. `preserve_gas_stellar_offset=True` (default) keeps the gas's own axis; `False` forces alignment. Measurements: `experiments/sweverett/tng_nndb/`
- **Redshift scaling**: TNG native z~0.01 spans ~1300". Always use `target_redshift=0.5-1.0` for Roman-like sub-arcsec observations
- **Empty velocity pixels**: set to 0, not NaN — cannot distinguish no-data from zero-velocity

### Gotchas

1. Separate rotation matrices for stellar vs gas (intentional)
2. Kinematic inc (from L) differs from morphological inc (from inertia tensor) by 5-15 deg
3. Inclination > 90 deg auto-flipped to equivalent < 90 deg view
4. CIC gridding recommended over NGP (smoother, flux-conserving)

---

## Workflow

### Makefile Targets

```bash
make install              # create klpipe conda env
make format               # black formatting
make check-format         # verify without modifying
make tutorials            # convert tutorial md → ipynb
make test-tutorials       # convert + execute all tutorials

# Testing
make test                 # fast generic tests (excludes slow, tng_diagnostics, grism_validation, cosmohub, roman_ensemble); downloads TNG50 on first run
make test-basic           # fast tests with no downloads (also excludes tng50); start here
make test-roman-ensemble  # Roman ensemble-campaign tier (fast, no-download subset)
make test-extended        # excludes tng_diagnostics, grism_validation, cosmohub (includes roman_ensemble)
make test-all             # full suite including TNG diagnostics
make test-fast            # same marker filter as `make test`, plus -x (stop at first failure)
make test-verbose         # verbose with stdout (-v -s)
make test-coverage        # coverage report (html + terminal)
make test-sampling        # MCMC tests (excl. nautilus)
make test-sampling-all    # all MCMC tests (incl. nautilus)
make test-tng             # TNG50 tests only
make test-tng-unit        # TNG50 unit tests (excl. slow diagnostics)
make test-tng-diagnostics # slow TNG diagnostic plots
make test-cosmohub        # real-catalog tests (needs make download-cosmohub-dev)
make test-galsim-reference # GalSim-chromatic reference cross-check
make clean-test           # remove tests/out/ and .coverage

# Diagnostics
make diagnostics          # HTML report of test diagnostic images
make show-diagnostics     # open most recent existing report
make diagnostics-pdf      # generate timestamped PDF report
make prune-diagnostics    # keep only latest file per day per extension

# Grism cross-code validation
make setup-validation-env     # clone + install geko validation env
make verify-geko-conventions  # verify geko parameter conventions
make render-validation-kl-pipe  # render 28 test combos via kl_pipe
make render-validation-geko     # render 28 test combos via geko
make test-grism-validation      # compare kl_pipe vs geko outputs
```

### Rules for AI Agents

1. **Branch naming**: `se/` prefix for user branches, `cc/` prefix for AI-created branches.
2. **Read before editing**: never propose changes to code you haven't read.
3. **Minimal changes**: don't add docstrings, comments, or type annotations to code you didn't change.
4. **JAX first**: prefer `jax.numpy` over `numpy` in model/likelihood code.
5. **Physical sanity checks**: verify units and dimensional consistency for any physics code.
6. **No AI attribution**: never include `Co-Authored-By`, "Generated with Claude Code", or similar AI-generated footers in commit messages, PR descriptions, or comments. All commits must show the user as sole author.
7. **Plan verification**: when a completed plan modifies test files, run `/test-integrity` before the final commit.

### PR Review Focus Categories

When creating PRs, organize the "Review focus" section into these tiers:

- **API** — public interfaces, model APIs, data structures reviewers should scrutinize
- **Internals** — implementation plumbing; review welcome but lower priority
- **Tests** — test infrastructure, tolerances, fixtures; FYI unless tolerance changes

Optionally flag individual items as **⚠ Critical** for correctness-sensitive code (physics, likelihood, coordinate transforms). Example:

```
## Review focus

**API:**
- `kl_pipe/psf.py` — PSF convolution API & FFT pipeline
- ⚠ `kl_pipe/transformation.py` — axis convention changes (critical)

**Internals:**
- `kl_pipe/sampling/numpyro.py` — NUTS backend

**Tests:**
- `tests/test_utils.py` — TestConfig tolerance system
```

### Environment

- **Conda env**: `klpipe` (from `conda-lock.yml`)
- **Package**: installed editable (`pip install -e .`)
- **Key deps**: JAX, NumPyro, BlackJAX, emcee, nautilus, GalSim, scipy, astropy, corner, ArviZ

---

## Adding New Models

1. Subclass `VelocityModel` or `IntensityModel`
2. Define `PARAMETER_NAMES` class tuple
3. Implement `evaluate_circular_velocity()` or `evaluate_in_disk_plane()`
4. Add `name` property returning unique string
5. Register in factory dict in `velocity.py` or `intensity.py`
6. Write unit tests + likelihood slice tests + optimizer recovery tests
7. Update `TestConfig` with parameter-specific tolerances if needed

## Adding New Samplers

1. Subclass `Sampler` in `kl_pipe/sampling/mysampler.py`
2. Set `requires_gradients`, `provides_evidence`, `config_class`
3. Implement `run() -> SamplerResult`
4. Add config dataclass in `configs.py` (if needed)
5. Register in `factory.py` `_register_builtins()`
6. Export in `sampling/__init__.py`
7. Write tests: config validation, velocity-only recovery, joint recovery, convergence

---

## Writing Style

All docs, markdown, READMEs, commit messages, and code comments:
- Concise, scientific tone
- No LLM-speak ("I'd be happy to...", "Great question!", "Certainly!")
- No emojis

---

## Never Do

- Never reduce test tolerances/scope to make tests pass without explicit human approval
- Never swallow exceptions or hide error details
- Never commit .env, credentials, or secrets
- Never add emojis to code, docs, or commits
- Never skip type hints on function signatures

---

## References

- @CONSTITUTION.md — core scientific values; consult when making scope/rigor tradeoffs
- @PARALLAX.md — scientific workflow rules; consult for hypothesis protocol, experiment manifests, agent handoff format

---

## Verification

After writing: `cat CLAUDE.md` to confirm no formatting issues. All module paths verified against actual codebase structure.
