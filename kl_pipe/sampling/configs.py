"""
Configuration classes for MCMC samplers.

Each sampler category has its own config class with only relevant fields,
avoiding confusion about which options apply to which samplers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any, Dict, Union
from pathlib import Path

import numpy as np
import yaml


@dataclass
class BaseSamplerConfig:
    """
    Minimal configuration shared by all samplers.

    Attributes
    ----------
    seed : int, optional
        Random seed for reproducibility. If None, uses system entropy.
    progress : bool
        Whether to show progress bar during sampling.
    """

    seed: Optional[int] = None
    progress: bool = True


@dataclass
class EnsembleSamplerConfig(BaseSamplerConfig):
    """
    Configuration for ensemble MCMC samplers (emcee, zeus).

    Ensemble samplers use multiple "walkers" that communicate to explore
    the posterior. They are gradient-free and work well for multi-modal
    distributions.

    Attributes
    ----------
    n_walkers : int
        Number of walkers in the ensemble. Should be at least 2 * n_params.
    n_iterations : int
        Total number of iterations to run (including burn-in).
    burn_in : int
        Number of initial iterations to discard as burn-in.
    thin : int
        Thinning factor for samples (keep every thin-th sample).
    moves : Any, optional
        Custom move proposals (emcee-specific). If None, uses default.
    vectorize : bool
        Whether the log_prob function can be vectorized over walkers.

    Examples
    --------
    >>> config = EnsembleSamplerConfig(
    ...     n_walkers=64,
    ...     n_iterations=5000,
    ...     burn_in=1000,
    ...     seed=42,
    ... )
    """

    n_walkers: int = 32
    n_iterations: int = 2000
    burn_in: int = 500
    thin: int = 1
    moves: Optional[Any] = None
    vectorize: bool = False

    def __post_init__(self):
        if self.n_walkers < 2:
            raise ValueError("n_walkers must be >= 2")
        if self.burn_in >= self.n_iterations:
            raise ValueError("burn_in must be < n_iterations")
        if self.thin < 1:
            raise ValueError("thin must be >= 1")


@dataclass
class NestedSamplerConfig(BaseSamplerConfig):
    """
    Configuration for nested sampling algorithms (nautilus, ultranest).

    Nested samplers explore the posterior by tracking iso-likelihood contours.
    They naturally provide evidence (marginal likelihood) estimates for
    model comparison.

    Attributes
    ----------
    n_live : int
        Number of live points. Higher values give more accurate evidence
        estimates but are slower.
    n_networks : int
        Number of neural networks in the ensemble (nautilus-specific).
    verbose : bool
        Whether to print detailed progress information.
    log_dir : str, optional
        Directory for saving checkpoints (ultranest-specific).
    resume : bool
        Whether to resume from a previous run (ultranest-specific).

    Examples
    --------
    >>> config = NestedSamplerConfig(
    ...     n_live=500,
    ...     seed=42,
    ... )
    """

    n_live: int = 500
    n_networks: int = 4
    verbose: bool = True
    log_dir: Optional[str] = None
    resume: bool = False


@dataclass
class GradientSamplerConfig(BaseSamplerConfig):
    """
    Configuration for gradient-based MCMC (BlackJAX HMC/NUTS).

    These samplers use the gradient of the log posterior to make
    efficient proposals. They require differentiable likelihoods
    (which JAX provides via autodiff).

    Attributes
    ----------
    n_samples : int
        Number of samples to draw (after warmup).
    n_warmup : int
        Number of warmup iterations for adaptation.
    max_tree_depth : int
        Maximum tree depth for NUTS. Higher values allow longer
        trajectories but are more expensive.
    target_acceptance : float
        Target acceptance probability for step size adaptation.
        Typically 0.6-0.9, with 0.8 being a good default.
    step_size : float
        Initial step size for HMC. Only used if not doing adaptation.
    num_integration_steps : int
        Number of leapfrog integration steps (HMC only, NUTS adapts this).
    algorithm : str
        Which algorithm to use: 'nuts' (default) or 'hmc'.

    Examples
    --------
    >>> config = GradientSamplerConfig(
    ...     n_samples=2000,
    ...     n_warmup=500,
    ...     seed=42,
    ... )
    """

    n_samples: int = 2000
    n_warmup: int = 500
    max_tree_depth: int = 10
    target_acceptance: float = 0.8
    step_size: float = 0.1
    num_integration_steps: int = 10
    algorithm: str = 'nuts'

    def __post_init__(self):
        if self.algorithm not in ('nuts', 'hmc'):
            raise ValueError(
                f"algorithm must be 'nuts' or 'hmc', got '{self.algorithm}'"
            )
        if not 0 < self.target_acceptance < 1:
            raise ValueError("target_acceptance must be in (0, 1)")


# =============================================================================
# NumPyro Sampler Configuration
# =============================================================================


class ReparamStrategy(str, Enum):
    """
    Strategy for numerical conditioning in gradient-based samplers.

    The Z-score reparameterization samples flat latent z-scores of
    unconstrained coordinates (``UnconstrainingTransform``), so all parameters
    have O(1) scale and no prior-truncation walls. It never changes the
    sampled density. This is critical
    for joint models where gradients can vary by 10^4+ across parameters.

    Attributes
    ----------
    NONE : str
        Sample the unconstrained coordinates directly (loc 0, scale 1).
        Poor conditioning for multi-scale problems.
    PRIOR : str
        Z-score by the prior's mean/std in unconstrained coordinates.
        Default choice; works well when the prior roughly matches the
        posterior scale.

    For posterior-informed conditioning (a MAP-based mass matrix that also
    captures parameter correlations) use ``InferenceTask.laplace_preconditioner``
    rather than a reparam strategy.
    """

    NONE = 'none'
    PRIOR = 'prior'


@dataclass
class NumpyroSamplerConfig(BaseSamplerConfig):
    """
    Configuration for NumPyro NUTS/HMC sampler.

    NumPyro provides robust gradient-based MCMC with superior mass matrix
    adaptation compared to raw BlackJAX. Recommended for joint models with
    parameters spanning multiple scales (e.g., intensity ~10^7, velocity ~10^3).

    The key feature is Z-score reparameterization via ``reparam_strategy``,
    which normalizes parameter scales to prevent numerical collapse.

    Attributes
    ----------
    n_samples : int
        Number of posterior samples per chain (after warmup).
    n_warmup : int
        Warmup iterations for step size and mass matrix adaptation.
    n_chains : int
        Number of independent chains. Multiple chains enable R-hat diagnostics.
        Minimum 4 chains recommended for reliable convergence assessment.
    dense_mass : bool
        Use dense (True) or diagonal (False) mass matrix. Dense handles
        parameter correlations but is O(n_params²). Default True for safety.
    max_tree_depth : int
        Maximum NUTS tree depth. Higher allows longer trajectories (2^depth
        leapfrog steps max). Increase if hitting depth limit frequently.
    target_accept_prob : float
        Target acceptance probability for dual averaging. 0.8 is standard;
        increase to 0.9-0.95 for challenging posteriors.
    reparam_strategy : ReparamStrategy
        Numerical conditioning strategy:

        - 'none': Sample unconstrained coordinates without z-scoring
        - 'prior': Z-score by the prior mean/std in unconstrained
          coordinates (default)

        For posterior-informed conditioning, use
        ``InferenceTask.laplace_preconditioner`` instead.
    chain_method : str or None
        How to run multiple chains:

        - None (default): auto-dispatch based on backend and device count
          (see below)
        - 'sequential': Run chains one after another (works everywhere)
        - 'parallel': Run chains in parallel via JAX pmap (requires
          ``jax.local_device_count() >= n_chains``; raises ``ValueError`` if
          not, rather than numpyro's silent sequential fallback)
        - 'vectorized': Vectorize across chains (single device, memory
          intensive)

        With ``chain_method=None``, ``NumpyroSampler`` resolves the method at
        run time: non-CPU backends dispatch to 'vectorized'; CPU with
        ``jax.local_device_count() >= n_chains`` (and more than one device)
        dispatches to 'parallel'; CPU otherwise falls back to 'sequential'.
        This makes 'sequential' the effective default on an unconfigured
        single-CPU-device machine (unchanged from the historical default),
        while opting into 'parallel' automatically once
        ``KLPIPE_CPU_DEVICES`` (see ``kl_pipe._devices``) provides enough host
        CPU devices. An explicit string always overrides auto-dispatch.
        'vectorized' was benchmarked ~2.5x slower than 'sequential' on CPU
        (vmap-ing the NUTS kernel adds overhead with no extra parallelism to
        exploit); it is expected to win only on GPU/TPU backends.
    save_warmup : bool
        Whether to save warmup samples in result.
    save_mass_matrix : bool
        Whether to save adapted inverse mass matrix in diagnostics.
        Off by default since it can be large for dense_mass=True.
    init_strategy : str
        Initialization strategy:

        - 'prior': latent z uniform in (-2, 2), i.e. within two prior
          standard deviations of the prior mean in unconstrained
          coordinates (default)
        - 'median': Start at z = 0 (prior mean in unconstrained coordinates)
        - 'jitter': z = 0 with a N(0, 0.1) perturbation

    Examples
    --------
    >>> # Default config (good for most joint models)
    >>> config = NumpyroSamplerConfig(
    ...     n_samples=2000,
    ...     n_warmup=1000,
    ...     n_chains=4,
    ...     seed=42,
    ... )

    >>> # For very challenging posteriors
    >>> config = NumpyroSamplerConfig(
    ...     n_samples=2000,
    ...     n_warmup=2000,
    ...     n_chains=4,
    ...     dense_mass=True,
    ...     target_accept_prob=0.9,
    ... )

    See Also
    --------
    GradientSamplerConfig : BlackJAX configuration (simpler but less robust)
    """

    n_samples: int = 2000
    n_warmup: int = 1000
    n_chains: int = 4

    dense_mass: bool = True
    max_tree_depth: int = 10
    target_accept_prob: float = 0.8

    reparam_strategy: ReparamStrategy = ReparamStrategy.PRIOR

    chain_method: Optional[str] = None
    save_warmup: bool = False
    save_mass_matrix: bool = False

    init_strategy: str = 'prior'

    # Laplace preconditioning (opt-in). 'none' = standard model-based NUTS
    # (unchanged). 'laplace' = find MAP + regularized inverse Hessian, use as a
    # fixed NUTS mass matrix initialized at the MAP, skipping the expensive
    # early-warmup transient (~2x faster warmup on correlated posteriors).
    precondition: str = 'none'
    n_map_starts: int = 4
    # Hessian evaluation for the Laplace preconditioner: 'fd' (default) =
    # central differences of the compiled gradient (no new compilation);
    # 'ad' = exact second-order autodiff (compiles a second-order graph per
    # call -- ~150 s per fit on the production config; float32-safe). See
    # InferenceTask.laplace_preconditioner.
    hessian_method: str = 'fd'
    # Sample the preconditioned path in unconstrained coordinates (log /
    # affine-logit bijections chosen from each prior's support bounds, with
    # the exact Jacobian in the potential and the MAP init + mass matrix
    # transformed consistently). Removes the -inf prior truncation walls that
    # NUTS trajectories otherwise cross (each crossing = a divergence); the
    # posterior in physical coordinates is unchanged by construction. Only
    # meaningful with precondition='laplace'.
    precondition_unconstrained: bool = False
    # Adapt the mass matrix during warmup, using the (possibly transformed)
    # Laplace inverse Hessian as the initial metric instead of freezing it.
    # Lets warmup correct directions the MAP Hessian mis-measures (e.g.
    # eig-floored soft directions), at the cost of dense-adaptation warmup
    # time. Only meaningful with precondition='laplace'.
    precondition_adapt_mass: bool = False
    # Explicit initial inverse mass matrix for the preconditioned NUTS kernel,
    # given in SAMPLING coordinates (unconstrained eta when
    # precondition_unconstrained, physical theta otherwise). Overrides the
    # (transformed) Laplace metric as the kernel's starting metric; with
    # precondition_adapt_mass warmup adaptation starts FROM it. Typical use:
    # donate the warmup-adapted metric recorded by a previous run of the SAME
    # fit (diagnostics['adapted_inverse_mass_matrix']) to an escalation rerun.
    # Only meaningful with precondition='laplace'; must be square, symmetric,
    # finite, and positive definite (dimension checked against the task at
    # run time).
    init_inverse_mass_matrix: Optional[np.ndarray] = None
    # Chain initial points for the preconditioned path: 'map_jitter' (every
    # chain at the MAP plus a 1% metric-scale jitter) or 'map_basins' (chain
    # 0 at the MAP, the next chains at the best endpoint of each competing
    # optimizer basin within chain_init_max_margin nats of the MAP, the rest
    # jittered) -- see kl_pipe.sampling.initialization.chain_inits.
    chain_init: str = 'map_jitter'
    chain_init_max_margin: float = 20.0
    # Two-stage warmup for the adapt-mass preconditioned path (opt-in with
    # warmup_metric='pooled'). Stage 1 is the standard adaptive warmup; the
    # draws of its last mass-matrix window are pooled over chains into one
    # regularized covariance (no Laplace admixture: blending the Laplace
    # metric in lost on every prototype fit and is unsafe at prior-wall MAPs);
    # stage 2 restarts every chain from its stage-1 position with that metric
    # frozen, warmup_stage2_draws of step-size warmup (mass adaptation again
    # only when warmup_stage2_adapt, which re-noises the metric per chain),
    # then the production draws. 'adapted' is the single-stage path.
    warmup_metric: str = 'adapted'
    warmup_stage2_draws: int = 50
    warmup_stage2_adapt: bool = False
    # laplace single-stage path only: run warmup and sampling as two calls so
    # per-draw warmup steps / accept / step size and the warmup vs sampling
    # wall split are recorded. Same algorithm, different RNG stream than the
    # one-call default, so off unless a run asks for it.
    record_warmup: bool = False

    def __post_init__(self):
        if not 0 < self.target_accept_prob < 1:
            raise ValueError("target_accept_prob must be in (0, 1)")
        if not isinstance(self.record_warmup, bool):
            raise ValueError(
                f"record_warmup must be a bool, got {self.record_warmup!r}"
            )
        if self.record_warmup and not (
            self.precondition == 'laplace' and self.warmup_metric == 'adapted'
        ):
            raise ValueError(
                "record_warmup requires precondition='laplace' and "
                "warmup_metric='adapted' (the pooled path records its own stages)"
            )
        if self.warmup_metric not in ('adapted', 'pooled'):
            raise ValueError(
                f"warmup_metric must be 'adapted' or 'pooled', got {self.warmup_metric!r}"
            )
        if self.warmup_metric == 'pooled' and not (
            self.precondition == 'laplace' and self.precondition_adapt_mass
        ):
            raise ValueError(
                "warmup_metric='pooled' requires precondition='laplace' and "
                "precondition_adapt_mass=True (stage 1 is the adaptive warmup)"
            )
        if (
            isinstance(self.warmup_stage2_draws, bool)
            or not isinstance(self.warmup_stage2_draws, int)
            or self.warmup_stage2_draws < 1
        ):
            raise ValueError(
                f"warmup_stage2_draws must be an int >= 1, got {self.warmup_stage2_draws!r}"
            )
        if not isinstance(self.warmup_stage2_adapt, bool):
            raise ValueError(
                f"warmup_stage2_adapt must be a bool, got {self.warmup_stage2_adapt!r}"
            )
        if self.precondition_unconstrained and self.precondition != 'laplace':
            raise ValueError(
                "precondition_unconstrained requires precondition='laplace'"
            )
        if self.precondition_adapt_mass and self.precondition != 'laplace':
            raise ValueError("precondition_adapt_mass requires precondition='laplace'")
        if self.init_inverse_mass_matrix is not None:
            if self.precondition != 'laplace':
                raise ValueError(
                    "init_inverse_mass_matrix requires precondition='laplace'"
                )
            m = np.asarray(self.init_inverse_mass_matrix, dtype=float)
            if m.ndim != 2 or m.shape[0] != m.shape[1]:
                raise ValueError(
                    f"init_inverse_mass_matrix must be a square 2D matrix, "
                    f"got shape {m.shape}"
                )
            if not np.all(np.isfinite(m)):
                raise ValueError("init_inverse_mass_matrix contains non-finite entries")
            if not np.allclose(m, m.T, rtol=0.0, atol=1e-10 * np.abs(m).max()):
                raise ValueError("init_inverse_mass_matrix must be symmetric")
            if np.linalg.eigvalsh(m).min() <= 0:
                raise ValueError("init_inverse_mass_matrix must be positive definite")
            self.init_inverse_mass_matrix = m
        if self.precondition not in ('none', 'laplace'):
            raise ValueError(
                f"precondition must be 'none' or 'laplace', got '{self.precondition}'"
            )
        if self.n_map_starts < 1:
            raise ValueError("n_map_starts must be >= 1")
        if self.hessian_method not in ('ad', 'fd'):
            raise ValueError(
                f"hessian_method must be 'ad' or 'fd', got '{self.hessian_method}'"
            )
        if self.n_chains < 1:
            raise ValueError("n_chains must be >= 1")
        if self.chain_method not in (None, 'sequential', 'parallel', 'vectorized'):
            raise ValueError(
                f"chain_method must be None (auto-dispatch), 'sequential', "
                f"'parallel', or 'vectorized', got '{self.chain_method}'"
            )
        if self.init_strategy not in ('prior', 'median', 'jitter'):
            raise ValueError(
                f"init_strategy must be 'prior', 'median', or 'jitter', "
                f"got '{self.init_strategy}'"
            )
        # Convert string to enum if needed
        if isinstance(self.reparam_strategy, str):
            try:
                object.__setattr__(
                    self, 'reparam_strategy', ReparamStrategy(self.reparam_strategy)
                )
            except ValueError:
                valid = [e.value for e in ReparamStrategy]
                raise ValueError(
                    f"reparam_strategy must be one of {valid}, "
                    f"got '{self.reparam_strategy}'"
                )


# =============================================================================
# YAML Configuration Loading
# =============================================================================

# Mapping from YAML prior type names to classes
PRIOR_TYPES = {
    'uniform': 'Uniform',
    'gaussian': 'Gaussian',
    'normal': 'Gaussian',
    'loguniform': 'LogUniform',
    'log_uniform': 'LogUniform',
    'lognormal': 'LogNormal',
    'log_normal': 'LogNormal',
    'truncated_normal': 'TruncatedNormal',
    'truncatednormal': 'TruncatedNormal',
}


def parse_prior_spec(spec: Union[dict, float, int]):
    """
    Parse a prior specification from YAML.

    Parameters
    ----------
    spec : dict or numeric
        Prior specification. If numeric, returns as fixed value.
        If dict, must have 'type' key specifying prior distribution.

    Returns
    -------
    Prior or float
        Prior instance or fixed value.

    Examples
    --------
    >>> parse_prior_spec(10.0)
    10.0
    >>> parse_prior_spec({'type': 'uniform', 'low': 0, 'high': 1})
    Uniform(0.0, 1.0)
    """
    from kl_pipe.priors import Uniform, Gaussian, LogUniform, LogNormal, TruncatedNormal

    if isinstance(spec, (int, float)):
        return float(spec)

    if not isinstance(spec, dict):
        raise TypeError(f"Prior spec must be dict or numeric, got {type(spec)}")

    if 'type' not in spec:
        raise ValueError("Prior spec dict must have 'type' key")

    prior_type = spec['type'].lower()

    if prior_type not in PRIOR_TYPES:
        available = ', '.join(PRIOR_TYPES.keys())
        raise ValueError(f"Unknown prior type '{prior_type}'. Available: {available}")

    # Get prior class
    prior_classes = {
        'Uniform': Uniform,
        'Gaussian': Gaussian,
        'LogUniform': LogUniform,
        'LogNormal': LogNormal,
        'TruncatedNormal': TruncatedNormal,
    }
    prior_class = prior_classes[PRIOR_TYPES[prior_type]]

    # Build kwargs, excluding 'type'
    kwargs = {k: v for k, v in spec.items() if k != 'type'}

    return prior_class(**kwargs)


@dataclass
class SamplingYAMLConfig:
    """
    Complete configuration for a sampling run loaded from YAML.

    This class is used to load and validate YAML configuration files
    that specify the full inference setup.

    Attributes
    ----------
    model_type : str
        Model type ('velocity', 'intensity', 'joint').
    velocity_model : str, optional
        Velocity model name (e.g., 'offset', 'centered').
    intensity_model : str, optional
        Intensity model name (e.g., 'inclined_exp').
    priors : dict
        Prior specifications for each parameter.
    sampler : str
        Sampler backend name ('emcee', 'nautilus', 'blackjax').
    sampler_config : dict
        Options for the sampler config.
    data : dict
        Data file paths and specifications.
    meta_pars : dict, optional
        Additional metadata (PSF, etc.).
    output : dict, optional
        Output configuration (paths, formats).
    """

    model_type: str
    priors: Dict[str, Any]
    sampler: str
    sampler_config: Dict[str, Any] = field(default_factory=dict)
    velocity_model: Optional[str] = None
    intensity_model: Optional[str] = None
    shared_params: Optional[list] = None
    data: Dict[str, Any] = field(default_factory=dict)
    meta_pars: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> 'SamplingYAMLConfig':
        """
        Load configuration from YAML file.

        Parameters
        ----------
        path : str or Path
            Path to YAML configuration file.

        Returns
        -------
        SamplingYAMLConfig
            Loaded configuration.
        """
        path = Path(path)

        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)

        return cls(**config_dict)

    def get_prior_dict(self):
        """
        Convert priors specification to PriorDict.

        Returns
        -------
        PriorDict
            Prior dictionary with parsed priors.
        """
        from kl_pipe.priors import PriorDict

        parsed = {}
        for name, spec in self.priors.items():
            parsed[name] = parse_prior_spec(spec)
        return PriorDict(parsed)

    def get_sampler_config(self) -> BaseSamplerConfig:
        """
        Convert sampler_config to appropriate config class.

        Returns
        -------
        BaseSamplerConfig
            Sampler configuration of the appropriate type.
        """
        sampler_lower = self.sampler.lower()

        if sampler_lower in ('emcee', 'zeus'):
            return EnsembleSamplerConfig(**self.sampler_config)
        elif sampler_lower in ('nautilus', 'ultranest'):
            return NestedSamplerConfig(**self.sampler_config)
        elif sampler_lower in ('blackjax',):
            return GradientSamplerConfig(**self.sampler_config)
        elif sampler_lower in ('numpyro', 'nuts', 'hmc'):
            return NumpyroSamplerConfig(**self.sampler_config)
        else:
            raise ValueError(f"Unknown sampler type: {self.sampler}")
