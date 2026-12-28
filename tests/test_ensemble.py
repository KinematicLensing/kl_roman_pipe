"""
Unit tests for the ensemble pipeline infrastructure (kl_pipe/ensemble/).

Covers spec/observation-config validation, deterministic expansion, the CRN
noise-seed rule, ring pairing, the filesystem ledger, and collation. The
fit execution path (worker/mocks) is exercised by the local shakedown and
a small marked integration test, not here -- these tests are fast and
fit-free.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from kl_pipe.ensemble import ledger
from kl_pipe.ensemble.expander import (
    build_manifest,
    compute_fit_id,
    expand,
    load_run,
    truth_from_row,
)
from kl_pipe.ensemble.mocks import build_fit_inputs
from kl_pipe.ensemble.scene import scene_priors, scene_truth_defaults
from kl_pipe.ensemble.spec import (
    EnsembleSpec,
    FoldingThresholdTier,
    ObservationConfig,
    PSFSpec,
)
from kl_pipe.priors import LogNormal, Uniform

pytestmark = pytest.mark.roman_ensemble

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY = REPO_ROOT / 'configs' / 'observation'
DEV_SPEC = REPO_ROOT / 'configs' / 'ensembles' / 'sigma_eps_cosi_dev.yaml'
P_GSNR_SPEC = REPO_ROOT / 'configs' / 'ensembles' / 'sigma_eps_gsnr_P_vista.yaml'


@pytest.fixture(scope='module')
def dev_spec() -> EnsembleSpec:
    return EnsembleSpec.from_yaml(DEV_SPEC)


@pytest.fixture(scope='module')
def canonical_q() -> ObservationConfig:
    return ObservationConfig.from_yaml(REGISTRY / 'canonical_Q.yaml')


def _spec_dict() -> dict:
    return yaml.safe_load(DEV_SPEC.read_text())


def _write_spec(tmp_path: Path, spec_dict: dict) -> Path:
    path = tmp_path / 'spec.yaml'
    path.write_text(yaml.safe_dump(spec_dict))
    return path


# ==============================================================================
# Spec + observation-config validation
# ==============================================================================


class TestSpecValidation:
    def test_dev_spec_loads(self, dev_spec):
        assert dev_spec.run_name == 'sigma_eps_cosi_dev'
        assert dev_spec.n_fits == 4
        assert 'vel.vcirc' in dev_spec.draw  # 'vcirc' alias resolved
        assert dev_spec.draw['vel.vcirc'].dist == 'lognormal_tf'

    def test_unknown_top_key_rejected(self, tmp_path):
        d = _spec_dict()
        d['typo_key'] = 1
        with pytest.raises(ValueError, match='unknown keys'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_flux_fixed_rejected(self, tmp_path):
        d = _spec_dict()
        d['population']['fixed']['flux'] = 1.0
        with pytest.raises(ValueError, match="'flux' is ambiguous"):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_unknown_draw_dist_rejected(self, tmp_path):
        d = _spec_dict()
        d['population']['draw']['z'] = {'dist': 'hlss_halpha_nz', 'low': 1, 'high': 2}
        with pytest.raises(ValueError, match='unknown draw dist'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_antithetic_g_rejected(self, tmp_path):
        d = _spec_dict()
        d['population']['ring'] = {'enabled': True, 'antithetic_g': True}
        with pytest.raises(NotImplementedError, match='antithetic_g'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_non_numpyro_sampler_rejected(self, tmp_path):
        d = _spec_dict()
        d['fit']['sampler'] = 'emcee'
        with pytest.raises(NotImplementedError, match='numpyro'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_sampled_z_rejected(self, tmp_path):
        d = _spec_dict()
        d['fit']['pin_z_to_truth'] = False
        with pytest.raises(NotImplementedError, match='sampled-z'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_grid_scheme_needs_component(self, tmp_path):
        d = _spec_dict()
        d['population']['shear'] = {'scheme': 'grid', 'grid': [-0.05, 0.0, 0.05]}
        with pytest.raises(ValueError, match='missing required keys'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_catalog_type_rejects_sampled_keys(self, tmp_path):
        # flipping a sampled spec to type: catalog must fail loudly on its
        # sampled-only keys (the catalog branch has its own strict schema,
        # covered in tests/test_population.py)
        d = _spec_dict()
        d['population']['type'] = 'catalog'
        # drop the sampled-mode snr block so the error under test (the
        # sampled-only population keys) is the one that fires, not the
        # catalog-mode snr-block rejection
        del d['observation']['snr']
        with pytest.raises(ValueError, match='unknown keys'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_old_flat_schema_rejected(self, tmp_path):
        # pre-hierarchical flat schema (top-level run_name/bank/...) must
        # raise loudly on its unknown keys, not half-parse
        old = {
            'run_name': 'legacy',
            'version': 1,
            'description': 'old flat schema',
            'seed': 1,
            'measurement': 'sigma_eps_vs_cosi',
            'bank': {'stratify': {'cosi': {'n_bins': 2, 'range': [0.3, 0.9]}}},
            'observed_config': 'canonical_Q',
            'broadband_snr': 100,
            'line_snr': 100,
        }
        with pytest.raises(ValueError, match='unknown keys'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, old))


class TestObservationConfig:
    def test_canonical_q_loads(self, canonical_q):
        assert canonical_q.bands == ('F087',)
        assert canonical_q.grism_rolls_deg == (0.0,)
        assert canonical_q.lines == ('Halpha',)
        assert len(canonical_q.content_hash) == 64

    def test_multi_line_rejected(self, tmp_path):
        raw = yaml.safe_load((REGISTRY / 'canonical_Q.yaml').read_text())
        raw['lines'] = ['Halpha', 'NII6584']
        path = tmp_path / 'bad.yaml'
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(NotImplementedError, match='single-Halpha'):
            ObservationConfig.from_yaml(path)

    def test_non_gaussian_psf_rejected(self, tmp_path):
        raw = yaml.safe_load((REGISTRY / 'canonical_Q.yaml').read_text())
        raw['psf']['grism'] = {'type': 'roman_wfi_complex'}
        path = tmp_path / 'bad.yaml'
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(NotImplementedError, match='gaussian'):
            ObservationConfig.from_yaml(path)

    def test_gaussian_psf_specs(self, canonical_q):
        assert canonical_q.band_psf['F087'].psf_type == 'gaussian'
        assert canonical_q.band_psf['F087'].fwhm_arcsec == 0.18
        assert canonical_q.grism_psf.psf_type == 'gaussian'
        assert canonical_q.grism_psf.fwhm_arcsec == 0.18

    def test_canonical_p_roman_loads(self):
        config = ObservationConfig.from_yaml(REGISTRY / 'canonical_P_roman.yaml')
        assert config.bands == ('F158', 'F184')
        assert config.grism_rolls_deg == (0.0, 45.0, 90.0, 135.0)
        assert config.grism_psf.psf_type == 'roman_wfi'
        assert all(psf.psf_type == 'roman_wfi' for psf in config.band_psf.values())


# ==============================================================================
# z-tiered fit folding_threshold (PSFSpec.folding_threshold_tiers)
# ==============================================================================


class TestFoldingThresholdTiers:
    """The z-tiered fit-kernel folding_threshold schedule and its validation.

    The rigor audit (docs/sessions/2026-07-18_roman_psf_rigor_audit.md) found
    ft=0.01 fit kernels safe for z <= 1.2 but wing-truncation-biased at z=1.9;
    the ruling is a two-tier schedule (ft=0.01 for z<=1.2, ft=5e-3 above). At
    the tight tier ft == the mock default 5e-3, so mock == fit by construction.
    """

    def _roman_block(self, **overrides) -> dict:
        block = {'type': 'roman_wfi', 'sca': 10, 'pupil_bin': 4}
        block.update(overrides)
        return block

    def _load_grism_psf(self, tmp_path, grism_block) -> PSFSpec:
        raw = yaml.safe_load((REGISTRY / 'canonical_P_roman.yaml').read_text())
        raw['psf']['grism'] = grism_block
        path = tmp_path / 'obs.yaml'
        path.write_text(yaml.safe_dump(raw))
        return ObservationConfig.from_yaml(path).grism_psf

    def test_two_tier_resolution(self, tmp_path):
        # ruling schedule: ft=0.01 for z<=1.2, tighter 5e-3 above
        block = self._roman_block(
            folding_threshold_tiers=[
                {'z_max': 1.2, 'ft': 0.01},
                {'z_max': None, 'ft': 5.0e-3},
            ]
        )
        psf = self._load_grism_psf(tmp_path, block)
        assert psf.folding_threshold is None
        assert len(psf.folding_threshold_tiers) == 2
        # z <= 1.2 -> loose tier (boundary inclusive)
        assert psf.resolve_fit_folding_threshold(0.55) == 0.01
        assert psf.resolve_fit_folding_threshold(1.2) == 0.01
        # z > 1.2 -> tight tier == mock default (zero mismatch by construction)
        assert psf.resolve_fit_folding_threshold(1.9) == 5.0e-3
        assert psf.resolve_fit_folding_threshold(2.5) == 5.0e-3

    def test_scalar_option_unchanged(self, tmp_path):
        psf = self._load_grism_psf(tmp_path, self._roman_block(folding_threshold=0.01))
        assert psf.folding_threshold == 0.01
        assert psf.folding_threshold_tiers is None
        # scalar is z-independent
        assert psf.resolve_fit_folding_threshold(0.5) == 0.01
        assert psf.resolve_fit_folding_threshold(1.9) == 0.01
        # unset defaults resolve to None (galsim default) at any z
        default_psf = self._load_grism_psf(tmp_path, self._roman_block())
        assert default_psf.resolve_fit_folding_threshold(1.9) is None

    def test_scalar_and_tiers_mutually_exclusive(self):
        with pytest.raises(ValueError, match='mutually exclusive'):
            PSFSpec(
                psf_type='roman_wfi',
                sca=10,
                pupil_bin=4,
                folding_threshold=0.01,
                folding_threshold_tiers=(
                    FoldingThresholdTier(z_max=1.2, ft=0.01),
                    FoldingThresholdTier(z_max=None, ft=5.0e-3),
                ),
            )

    def test_final_tier_must_be_open(self):
        with pytest.raises(ValueError, match='final tier must have z_max: null'):
            PSFSpec(
                psf_type='roman_wfi',
                sca=10,
                pupil_bin=4,
                folding_threshold_tiers=(
                    FoldingThresholdTier(z_max=1.2, ft=0.01),
                    FoldingThresholdTier(z_max=2.0, ft=5.0e-3),
                ),
            )

    def test_only_final_tier_may_be_open(self):
        with pytest.raises(ValueError, match='only the final tier'):
            PSFSpec(
                psf_type='roman_wfi',
                sca=10,
                pupil_bin=4,
                folding_threshold_tiers=(
                    FoldingThresholdTier(z_max=None, ft=0.01),
                    FoldingThresholdTier(z_max=None, ft=5.0e-3),
                ),
            )

    def test_z_max_must_increase(self):
        with pytest.raises(ValueError, match='strictly increasing'):
            PSFSpec(
                psf_type='roman_wfi',
                sca=10,
                pupil_bin=4,
                folding_threshold_tiers=(
                    FoldingThresholdTier(z_max=1.5, ft=0.01),
                    FoldingThresholdTier(z_max=1.2, ft=8.0e-3),
                    FoldingThresholdTier(z_max=None, ft=5.0e-3),
                ),
            )

    def test_tier_ft_out_of_range_rejected(self):
        with pytest.raises(ValueError, match='ft must be a float in'):
            PSFSpec(
                psf_type='roman_wfi',
                sca=10,
                pupil_bin=4,
                folding_threshold_tiers=(
                    FoldingThresholdTier(z_max=1.2, ft=1.5),
                    FoldingThresholdTier(z_max=None, ft=5.0e-3),
                ),
            )

    def test_mock_must_be_at_least_as_accurate_as_tightest_tier(self):
        # mock (0.008) looser than the tight tier ft (5e-3) -> mock less
        # accurate than the fit at high z -> reject
        with pytest.raises(ValueError, match='at least as accurate'):
            PSFSpec(
                psf_type='roman_wfi',
                sca=10,
                pupil_bin=4,
                mock_folding_threshold=8.0e-3,
                folding_threshold_tiers=(
                    FoldingThresholdTier(z_max=1.2, ft=0.01),
                    FoldingThresholdTier(z_max=None, ft=5.0e-3),
                ),
            )

    def test_tiers_rejected_for_gaussian(self):
        with pytest.raises(ValueError, match='roman_wfi-only'):
            PSFSpec(
                psf_type='gaussian',
                fwhm_arcsec=0.18,
                folding_threshold_tiers=(FoldingThresholdTier(z_max=None, ft=5.0e-3),),
            )

    def test_resolve_requires_finite_z_for_tiers(self):
        psf = PSFSpec(
            psf_type='roman_wfi',
            sca=10,
            pupil_bin=4,
            folding_threshold_tiers=(
                FoldingThresholdTier(z_max=1.2, ft=0.01),
                FoldingThresholdTier(z_max=None, ft=5.0e-3),
            ),
        )
        with pytest.raises(ValueError, match='finite numeric z'):
            psf.resolve_fit_folding_threshold(None)

    def test_yaml_tier_missing_ft_rejected(self, tmp_path):
        block = self._roman_block(
            folding_threshold_tiers=[{'z_max': 1.2}, {'z_max': None, 'ft': 5.0e-3}]
        )
        with pytest.raises(ValueError, match='missing required keys'):
            self._load_grism_psf(tmp_path, block)

    def test_yaml_tier_unknown_key_rejected(self, tmp_path):
        block = self._roman_block(
            folding_threshold_tiers=[
                {'z_max': 1.2, 'ft': 0.01, 'bogus': 1},
                {'z_max': None, 'ft': 5.0e-3},
            ]
        )
        with pytest.raises(ValueError, match='unknown keys'):
            self._load_grism_psf(tmp_path, block)


# ==============================================================================
# Scene
# ==============================================================================


class TestScene:
    def test_truth_defaults_broadcast(self, dev_spec, canonical_q):
        truth = scene_truth_defaults(canonical_q, {'h_over_r': 0.2, 'x0': 0.1})
        for comp in ('F087', 'Halpha', 'Halpha.cont'):
            assert truth[f'{comp}.h_over_r'] == 0.2
            assert truth[f'{comp}.x0'] == 0.1
            assert truth[f'{comp}.y0'] == 0.0

    def test_unknown_fixed_key_rejected(self, canonical_q):
        with pytest.raises(ValueError, match='not a scene parameter'):
            scene_truth_defaults(canonical_q, {'F999.flux': 1.0})

    def test_priors_self_consistent(self, dev_spec, canonical_q):
        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.6,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 210.0,
                'z': 1.3,
            }
        )
        priors = scene_priors(truth, canonical_q, dev_spec)

        # position angle: full-circle fit prior (both rotation directions)
        from kl_pipe.priors import CircularUniform

        th = priors.get_prior('theta_int')
        assert isinstance(th, CircularUniform)
        assert np.isclose(th.period, 2 * np.pi) and th.bounds == (None, None)
        vc = priors.get_prior('vel.vcirc')
        assert isinstance(vc, LogNormal)
        assert np.isclose(vc.median, 200.0)
        assert np.isclose(vc.sigma, 0.08 * np.log(10.0))
        # stratified cosi gets the population prior over the stratify range
        assert priors.get_prior('cosi').bounds == dev_spec.stratify_range
        # z pinned to the per-fit truth
        assert priors.fixed_values['z'] == 1.3
        # every declared parameter has a truth value
        all_names = set(priors.sampled_names) | set(priors.fixed_names)
        assert all_names <= set(truth)


# ==============================================================================
# Expander
# ==============================================================================


class TestExpander:
    def test_fit_id_frozen(self):
        """fit_id scheme is load-bearing for resume; freeze one value."""
        # provenance: sha1('run|1|0|0|0|0|0|0')[:16]. Scheme extended with
        # the sweep_step field 2026-07-14 (config-sweep axes), deliberately
        # invalidating pre-sweep scratch run dirs (no production campaigns
        # existed). Changing it again invalidates every existing run dir.
        assert compute_fit_id('run', 1, 0, 0, 0, 0, 0) == 'cd30f915609fe425'
        assert compute_fit_id('run', 1, 0, 0, 0, 0, 0, 0) == 'cd30f915609fe425'

    def test_deterministic(self, dev_spec, canonical_q):
        m1 = build_manifest(dev_spec, canonical_q)
        m2 = build_manifest(dev_spec, canonical_q)
        pd.testing.assert_frame_equal(m1, m2)

    def test_row_count_and_unique_ids(self, dev_spec, canonical_q):
        m = build_manifest(dev_spec, canonical_q)
        assert len(m) == dev_spec.n_fits
        assert m['fit_id'].is_unique

    def test_truths_within_populations(self, dev_spec, canonical_q):
        m = build_manifest(dev_spec, canonical_q)
        assert m['truth.theta_int'].between(0, np.pi).all()
        assert m['truth.z'].between(1.0, 1.9).all()
        assert (m['truth.g1'] == 0.05).all()
        lo, hi = dev_spec.stratify_range
        assert m['truth.cosi'].between(lo, hi).all()

    def test_crn_noise_seed_constant_across_shear_grid(self, tmp_path, canonical_q):
        d = _spec_dict()
        d['population']['shear'] = {
            'scheme': 'grid',
            'component': 'g1',
            'grid': [-0.05, -0.01, 0.01, 0.05],
        }
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        m = build_manifest(spec, canonical_q)
        for _, group in m.groupby(['cosi_bin', 'galaxy_id', 'noise_rep']):
            assert group['noise_seed'].nunique() == 1  # CRN along shear
            assert group['shear_step'].nunique() == len(group)
        # but fresh noise across galaxies
        assert m.groupby('noise_seed').ngroups == (
            spec.stratify_n_bins * spec.n_gal_per_bin * spec.m_noise
        )

    def test_independent_noise_across_reps(self, tmp_path, canonical_q):
        d = _spec_dict()
        d['run']['noise_reps'] = 3
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        m = build_manifest(spec, canonical_q)
        for _, group in m.groupby(['cosi_bin', 'galaxy_id']):
            assert group['noise_seed'].nunique() == 3

    def test_ring_pairs(self, tmp_path, canonical_q):
        d = _spec_dict()
        d['population']['ring'] = {'enabled': True}
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        m = build_manifest(spec, canonical_q)
        assert len(m) == 2 * 4
        by_id = m.set_index('fit_id')
        for _, row in m.iterrows():
            partner = by_id.loc[row['ring_partner_id']]
            assert partner['ring_partner_id'] == row['fit_id']  # reciprocal
            dtheta = (partner['truth.theta_int'] - row['truth.theta_int']) % np.pi
            assert np.isclose(dtheta, np.pi / 2)
            # identical intrinsics + shear, independent noise
            assert partner['truth.vel.vcirc'] == row['truth.vel.vcirc']
            assert partner['truth.g1'] == row['truth.g1']
            assert partner['noise_seed'] != row['noise_seed']

    def test_subset_policy(self, tmp_path, canonical_q):
        d = _spec_dict()
        d['output'] = {'save_chains': 'subset', 'save_mocks': 'none'}
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        m = build_manifest(spec, canonical_q)
        # one diagnostic fit per cosi bin
        assert m['save_chains'].sum() == spec.stratify_n_bins
        assert not m['save_mocks'].any()

    def test_truth_from_row_roundtrip(self, dev_spec, canonical_q):
        m = build_manifest(dev_spec, canonical_q)
        truth = truth_from_row(m.iloc[0])
        assert truth['cosi'] == m.iloc[0]['truth.cosi']
        assert 'vel.vcirc' in truth
        assert not any(k.startswith('truth.') for k in truth)

    def test_expand_provenance_and_reload(self, tmp_path):
        run_dir = expand(DEV_SPEC, REGISTRY, tmp_path / 'runs')
        record = json.loads((run_dir / 'provenance' / 'expansion.json').read_text())
        assert record['n_fits'] == 4
        assert len(record['observation_config_hash']) == 64
        spec, config, manifest = load_run(run_dir)
        assert len(manifest) == 4
        # snapshot, not live registry: hash matches the copied file
        assert config.content_hash == record['observation_config_hash']
        # resolved spec: every fit knob written out; reload is identical
        resolved_path = run_dir / 'provenance' / 'ensemble_spec_resolved.yaml'
        resolved = yaml.safe_load(resolved_path.read_text())
        raw = yaml.safe_load(Path(DEV_SPEC).read_text())
        for key in (
            'pa_prior',
            'eig_floor_mode',
            'map_bounded',
            'chain_init',
            'hessian_method',
            'max_tree_depth',
        ):
            assert key not in raw['fit'], f"{key} set in DEV_SPEC; pick another"
            assert key in resolved['fit']
        assert resolved['fit']['escalation']['continue_block'] == 300
        assert resolved['model']['render']['line_window_mode'] == 'global'
        assert EnsembleSpec.from_yaml(resolved_path) == spec
        assert record['resolved_spec_hash'] != record['spec_hash']
        # the reload reads the resolved spec, so an edited default in the
        # original file does not leak into it
        assert spec == EnsembleSpec.from_yaml(resolved_path)
        resolved_path.unlink()
        with pytest.warns(UserWarning, match='resolved'):
            load_run(run_dir)

    def test_expand_refuses_overwrite(self, tmp_path):
        expand(DEV_SPEC, REGISTRY, tmp_path / 'runs')
        with pytest.raises(FileExistsError, match='overwrite'):
            expand(DEV_SPEC, REGISTRY, tmp_path / 'runs')


# ==============================================================================
# Ledger
# ==============================================================================


@pytest.fixture
def run_dir(tmp_path):
    return expand(DEV_SPEC, REGISTRY, tmp_path / 'runs')


class TestLedger:
    def test_claim_is_exclusive(self, run_dir):
        assert ledger.try_claim(run_dir, 'abc123')
        assert not ledger.try_claim(run_dir, 'abc123')
        ledger.release_claim(run_dir, 'abc123')
        assert ledger.try_claim(run_dir, 'abc123')

    def test_status_lifecycle(self, run_dir):
        fid = 'fit0001'
        assert ledger.fit_status(run_dir, fid, 30.0) == 'never_run'
        ledger.try_claim(run_dir, fid)
        assert ledger.fit_status(run_dir, fid, 30.0) == 'in_progress'
        ledger.mark_done(run_dir, fid)
        assert ledger.fit_status(run_dir, fid, 30.0) == 'succeeded'

    def test_failed_status(self, run_dir):
        fid = 'fit0002'
        ledger.try_claim(run_dir, fid)
        ledger.mark_failed(run_dir, fid, 'boom')
        assert ledger.fit_status(run_dir, fid, 30.0) == 'failed'
        ledger.clear_failed(run_dir, fid)
        ledger.release_claim(run_dir, fid)
        assert ledger.fit_status(run_dir, fid, 30.0) == 'never_run'

    def test_stale_claim_dead_pid(self, run_dir):
        fid = 'fit0003'
        ledger.try_claim(run_dir, fid)
        # rewrite the claim meta with a dead pid on this host
        claim = run_dir / 'status' / 'claims' / fid / 'claim.json'
        meta = json.loads(claim.read_text())
        meta['pid'] = _dead_pid()
        claim.write_text(json.dumps(meta))
        assert ledger.fit_status(run_dir, fid, 30.0) == 'stale'

    def test_tally(self, run_dir):
        _, _, manifest = load_run(run_dir)
        ids = manifest['fit_id'].tolist()
        ledger.try_claim(run_dir, ids[0])
        ledger.mark_done(run_dir, ids[0])
        ledger.try_claim(run_dir, ids[1])
        ledger.mark_failed(run_dir, ids[1], 'x')
        groups = ledger.tally(run_dir, ids, 30.0)
        assert groups['succeeded'] == [ids[0]]
        assert groups['failed'] == [ids[1]]
        assert sorted(groups['never_run']) == sorted(ids[2:])


def _dead_pid() -> int:
    # spawn-and-reap gives a pid guaranteed dead and unlikely reused yet
    import subprocess

    proc = subprocess.Popen(['true'])
    proc.wait()
    return proc.pid


# ==============================================================================
# Collate
# ==============================================================================


class TestCollate:
    def test_collate_and_join(self, run_dir):
        from kl_pipe.ensemble.collate import analysis_table, collate_results

        _, _, manifest = load_run(run_dir)
        for _, row in manifest.iterrows():
            pd.DataFrame(
                [{'fit_id': row['fit_id'], 'status': 'succeeded', 'post.g1.mean': 0.05}]
            ).to_parquet(run_dir / 'results' / f"{row['fit_id']}.parquet", index=False)
        results = collate_results(run_dir)
        assert len(results) == len(manifest)
        table = analysis_table(run_dir)
        assert len(table) == len(manifest)
        assert 'truth.g1' in table.columns
        assert 'post.g1.mean' in table.columns

    def test_collate_empty_raises(self, run_dir):
        from kl_pipe.ensemble.collate import collate_results

        with pytest.raises(FileNotFoundError, match='no per-fit result'):
            collate_results(run_dir)

    def test_write_collated_table_carries_priors(self, run_dir):
        from kl_pipe.ensemble.collate import collate_results, write_collated_table

        _, _, manifest = load_run(run_dir)
        for _, row in manifest.iterrows():
            pd.DataFrame(
                [
                    {
                        'fit_id': row['fit_id'],
                        'status': 'succeeded',
                        'post.g1.mean': 0.05,
                        'has_chains': True,
                        # flat prior columns as the worker emits them
                        'prior.g1.dist': 'gaussian',
                        'prior.g1.loc': 0.0,
                        'prior.g1.scale': 0.2,
                        'prior.g1.low': None,
                        'prior.g1.high': None,
                    }
                ]
            ).to_parquet(run_dir / 'results' / f"{row['fit_id']}.parquet", index=False)
        collate_results(run_dir)
        out_path = write_collated_table(run_dir)

        # self-identifying filename carries the run name
        assert out_path.name == f'{run_dir.name}_collated.parquet'
        assert out_path.exists()
        table = pd.read_parquet(out_path)
        assert len(table) == len(manifest)
        # truth (join) + fitted + priors + chains flag all present in one table
        assert 'truth.g1' in table.columns
        assert 'post.g1.mean' in table.columns
        assert 'has_chains' in table.columns
        assert table['prior.g1.dist'].iloc[0] == 'gaussian'
        assert table['prior.g1.scale'].iloc[0] == 0.2

    def test_scene_priors_describe_matches_config(self, dev_spec, canonical_q):
        # the production shear prior serializes to the configured width
        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.6,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 210.0,
                'z': 1.3,
            }
        )
        desc = scene_priors(truth, canonical_q, dev_spec).describe()
        assert desc['g1']['dist'] == 'gaussian'
        assert desc['g1']['loc'] == 0.0
        assert desc['g1']['scale'] == dev_spec.shear_fit_prior_sigma
        # a truth-pinned param is recorded as fixed
        assert desc['z']['dist'] == 'fixed'

    def test_scene_priors_flat_shear_option(self, dev_spec, canonical_q):
        import dataclasses

        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.6,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 210.0,
                'z': 1.3,
            }
        )
        flat = dataclasses.replace(
            dev_spec, shear_fit_prior_type='uniform', shear_fit_prior_halfwidth=0.3
        )
        desc = scene_priors(truth, canonical_q, flat).describe()
        for g in ('g1', 'g2'):
            assert desc[g]['dist'] == 'uniform'
            assert desc[g]['low'] == -0.3 and desc[g]['high'] == 0.3
        bad = dataclasses.replace(dev_spec, shear_fit_prior_type='boxcar')
        with pytest.raises(ValueError, match="shear_prior_type"):
            scene_priors(truth, canonical_q, bad)

    def test_is_catastrophic_thresholds(self):
        from kl_pipe.ensemble.collate import (
            CATASTROPHIC_DIV_RATE,
            CATASTROPHIC_RHAT,
            is_catastrophic,
        )

        # either broken-chain condition trips it; a clean fit does not
        assert is_catastrophic(
            {'max_rhat': CATASTROPHIC_RHAT + 0.1, 'divergence_rate': 0.0}
        )
        assert is_catastrophic(
            {'max_rhat': 1.0, 'divergence_rate': CATASTROPHIC_DIV_RATE + 0.01}
        )
        assert not is_catastrophic({'max_rhat': 1.0, 'divergence_rate': 0.0})

    def test_count_catastrophic_over_succeeded(self, run_dir):
        from kl_pipe.ensemble.collate import count_catastrophic

        _, _, manifest = load_run(run_dir)
        ids = manifest['fit_id'].tolist()
        # two catastrophic (bad rhat / bad div), one clean; all recorded succeeded
        quality = [
            {'max_rhat': 1.75, 'divergence_rate': 0.1},
            {'max_rhat': 1.0, 'divergence_rate': 0.94},
            {'max_rhat': 1.005, 'divergence_rate': 0.02},
        ]
        succeeded = ids[:3]
        for fid, q in zip(succeeded, quality):
            pd.DataFrame([{'fit_id': fid, 'status': 'succeeded', **q}]).to_parquet(
                run_dir / 'results' / f'{fid}.parquet', index=False
            )
        assert count_catastrophic(run_dir, succeeded) == 2

    def test_count_catastrophic_missing_result_raises(self, run_dir):
        from kl_pipe.ensemble.collate import count_catastrophic

        # a fit reported succeeded but with no result file is an inconsistency
        with pytest.raises(FileNotFoundError, match='no result file'):
            count_catastrophic(run_dir, ['ghostfit'])

    def test_print_tally_reports_catastrophic(self, run_dir, capsys):
        from kl_pipe.ensemble.collate import print_tally

        _, _, manifest = load_run(run_dir)
        ids = manifest['fit_id'].tolist()
        # one clean + one catastrophic succeeded fit
        for fid, q in zip(
            ids[:2],
            [
                {'max_rhat': 1.005, 'divergence_rate': 0.0},
                {'max_rhat': 1.6, 'divergence_rate': 0.9},
            ],
        ):
            ledger.try_claim(run_dir, fid)
            ledger.mark_done(run_dir, fid)
            pd.DataFrame([{'fit_id': fid, 'status': 'succeeded', **q}]).to_parquet(
                run_dir / 'results' / f'{fid}.parquet', index=False
            )
        print_tally(run_dir)
        out = capsys.readouterr().out
        assert 'succeeded    2  (catastrophic: 1)' in out


# ==============================================================================
# Config-sweep axis (emission-line SNR)
# ==============================================================================

GSNR_SPEC = REPO_ROOT / 'configs' / 'ensembles' / 'sigma_eps_gsnr_dev.yaml'


class TestLineSnrSweep:
    @pytest.fixture(scope='class')
    def gsnr_spec(self) -> EnsembleSpec:
        return EnsembleSpec.from_yaml(GSNR_SPEC)

    def test_spec_loads(self, gsnr_spec):
        assert gsnr_spec.measurement == 'sigma_eps_vs_line_snr'
        assert gsnr_spec.sweep_values == (30.0, 50.0, 100.0)
        assert gsnr_spec.n_fits == 6
        assert 'cosi' in gsnr_spec.draw

    def test_top_level_line_snr_conflict(self, tmp_path, gsnr_spec):
        d = yaml.safe_load(GSNR_SPEC.read_text())
        d['observation']['snr']['line'] = 30
        with pytest.raises(ValueError, match='conflicts with the'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_cosi_must_be_drawn(self, tmp_path):
        d = yaml.safe_load(GSNR_SPEC.read_text())
        del d['population']['draw']['cosi']
        with pytest.raises(ValueError, match='cosi in population.draw'):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))

    def test_crn_across_sweep(self, gsnr_spec, canonical_q):
        """Same galaxy: identical truth + noise seed at every SNR step."""
        m = build_manifest(gsnr_spec, canonical_q)
        assert len(m) == 6
        assert sorted(m['line_snr'].unique()) == [30.0, 50.0, 100.0]
        assert (m['broadband_snr'] == 100.0).all()
        for _, group in m.groupby('galaxy_id'):
            assert len(group) == 3  # one row per SNR step
            assert group['noise_seed'].nunique() == 1  # CRN
            for col in ('truth.cosi', 'truth.theta_int', 'truth.vel.vcirc', 'truth.z'):
                assert group[col].nunique() == 1  # same galaxy
        # distinct galaxies still get independent noise
        assert m.groupby('noise_seed').ngroups == 2

    def test_cosi_drawn_prior(self, gsnr_spec, canonical_q):
        """Drawn cosi carries its generating distribution as the fit prior."""
        truth = scene_truth_defaults(canonical_q, gsnr_spec.fixed)
        truth.update(
            {
                'cosi': 0.5,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 200.0,
                'z': 1.2,
            }
        )
        priors = scene_priors(truth, canonical_q, gsnr_spec)
        assert isinstance(priors.get_prior('cosi'), Uniform)
        assert priors.get_prior('cosi').bounds == (0.1, 1.0)

    def test_axis_helper(self, gsnr_spec, dev_spec):
        from kl_pipe.ensemble.diagnostics import measurement_axis

        assert measurement_axis(gsnr_spec)[:2] == ('sweep_step', 'line_snr')
        assert measurement_axis(dev_spec)[:2] == ('cosi_bin', 'truth.cosi')


# ==============================================================================
# Emission-line SNR convention
# ==============================================================================


def test_grism_noise_is_line_normalized(dev_spec, canonical_q):
    """Grism noise variance is the emission-LINE matched filter
    (var = ||line||^2 / line_snr^2), NOT the continuum-inflated whole stamp,
    and scales as 1/line_snr^2. Guards the line-SNR convention wiring so a
    regression back to whole-stamp normalization fails loudly. Deterministic
    (no sampling, no seed dependence)."""
    truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
    truth.update(
        {
            'cosi': 0.5,
            'theta_int': 0.6,
            'g1': 0.02,
            'g2': -0.01,
            'vel.vcirc': 200.0,
            'z': 1.2,
        }
    )
    line_truth = {
        k: (0.0 if k.endswith('.cont.flux_per_nm') else v) for k, v in truth.items()
    }

    def first_grism_var(line_snr):
        inp = build_fit_inputs(
            truth,
            12345,
            dev_spec,
            canonical_q,
            band_snrs={b: 100.0 for b in canonical_q.bands},
            line_snr=line_snr,
        )
        obs = next(iter(inp.grism_obs.values()))
        var = float(np.asarray(obs.variance))
        full = np.asarray(inp.source.render_grism(truth, obs))
        line = np.asarray(inp.source.render_grism(line_truth, obs))
        return var, float(np.sum(full**2)), float(np.sum(line**2))

    var40, full_power, line_power = first_grism_var(40.0)
    # normalized on the LINE, not the whole stamp
    assert var40 == pytest.approx(line_power / 40.0**2, rel=1e-6)
    # continuum is present, so the line carries strictly less power than the
    # whole stamp -- i.e. this is demonstrably NOT the whole-stamp convention
    assert line_power < full_power

    var80, _, _ = first_grism_var(80.0)
    # matched-filter SNR: doubling line_snr quarters the variance
    assert var80 == pytest.approx(var40 / 4.0, rel=1e-6)


@pytest.mark.slow
def test_donor_mass_matrix_symmetrizes_working_precision_roundoff():
    """A float32 warmup-adapted metric carries ~1e-7 relative asymmetry; the
    donor must come back exactly symmetric in float64 (so the sampler config's
    fp64 symmetry check accepts it) and pooled over chains. Asymmetry beyond
    roundoff is refused."""
    from kl_pipe.ensemble.worker import _donor_mass_matrix

    rng = np.random.default_rng(3)
    A = rng.normal(size=(5, 5))
    base = A @ A.T + 5.0 * np.eye(5)
    noise = 3e-7 * rng.normal(size=(2, 5, 5)) * np.abs(base).max()
    stacked = (base[None] + noise).astype(np.float32)
    assert np.abs(stacked[0] - stacked[0].T).max() > 1e-10 * np.abs(base).max()

    donor = _donor_mass_matrix({'adapted_inverse_mass_matrix': stacked})
    assert donor.dtype == np.float64
    np.testing.assert_array_equal(donor, donor.T)
    # pooled donor recovers the base to the injected noise level
    np.testing.assert_allclose(donor, base, rtol=0.0, atol=1e-6 * np.abs(base).max())

    bad = base.copy()
    bad[0, 1] += 1e-2 * np.abs(base).max()
    with pytest.raises(RuntimeError, match='asymmetric beyond'):
        _donor_mass_matrix({'adapted_inverse_mass_matrix': bad})
    with pytest.raises(RuntimeError, match='none found'):
        _donor_mass_matrix({})


def test_hessian_method_spec_knob(dev_spec):
    import dataclasses

    assert dev_spec.hessian_method == 'fd'
    assert dataclasses.replace(dev_spec, hessian_method='ad').hessian_method == 'ad'
    with pytest.raises(ValueError, match="hessian_method"):
        dataclasses.replace(dev_spec, hessian_method='bfgs')


def test_local_window_spec_knob_reaches_fit_obs_only(dev_spec, canonical_q):
    """model.render.line_window_mode switches the FIT observations' deposit
    window; the mock data vector stays on the global window (bit-identical)."""
    import dataclasses

    truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
    truth.update(
        {
            'cosi': 0.5,
            'theta_int': 0.6,
            'g1': 0.02,
            'g2': -0.01,
            'vel.vcirc': 200.0,
            'z': 1.2,
        }
    )
    local_spec = dataclasses.replace(dev_spec, render_line_window_mode='local')
    kw = dict(band_snrs={b: 100.0 for b in canonical_q.bands}, line_snr=40.0)
    inp_g = build_fit_inputs(truth, 12345, dev_spec, canonical_q, **kw)
    inp_l = build_fit_inputs(truth, 12345, local_spec, canonical_q, **kw)
    for key, obs_l in inp_l.grism_obs.items():
        obs_g = inp_g.grism_obs[key]
        assert obs_l.line_window_mode == 'local' and obs_g.line_window_mode == 'global'
        np.testing.assert_array_equal(np.asarray(obs_l.data), np.asarray(obs_g.data))
    with pytest.raises(ValueError, match="line_window_mode"):
        dataclasses.replace(dev_spec, render_line_window_mode='nearest')


def test_line_kernel_spec_knob_reaches_mock_and_fit(dev_spec, canonical_q):
    """model.render.line_kernel sets the dispersion-axis kernel of BOTH the mock
    data vector and the fit observations (default keys6); 'tent' reproduces
    the pre-keys6 renders."""
    import dataclasses

    assert dev_spec.render_line_kernel == 'keys6'
    truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
    truth.update(
        {
            'cosi': 0.5,
            'theta_int': 0.6,
            'g1': 0.02,
            'g2': -0.01,
            'vel.vcirc': 200.0,
            'z': 1.2,
        }
    )
    tent_spec = dataclasses.replace(dev_spec, render_line_kernel='tent')
    kw = dict(band_snrs={b: 100.0 for b in canonical_q.bands}, line_snr=40.0)
    inp_k = build_fit_inputs(truth, 12345, dev_spec, canonical_q, **kw)
    inp_t = build_fit_inputs(truth, 12345, tent_spec, canonical_q, **kw)
    for key, obs_k in inp_k.grism_obs.items():
        obs_t = inp_t.grism_obs[key]
        assert obs_k.line_kernel == 'keys6' and obs_t.line_kernel == 'tent'
        # mock data differ (kernel reaches the truth render)
        assert not np.array_equal(np.asarray(obs_k.data), np.asarray(obs_t.data))
    with pytest.raises(ValueError, match="line_kernel"):
        dataclasses.replace(dev_spec, render_line_kernel='cubic')


def test_load_run_without_line_kernel_rebuilds_with_tent(run_dir):
    """A run dir whose resolved spec predates model.render.line_kernel ran with
    the tent kernel; load_run must restore that (loudly), not the new default."""
    import yaml

    from kl_pipe.ensemble.expander import RESOLVED_SPEC_NAME, load_run

    spec, _, _ = load_run(run_dir)
    assert spec.render_line_kernel == 'keys6'
    path = run_dir / 'provenance' / RESOLVED_SPEC_NAME
    raw = yaml.safe_load(path.read_text())
    assert raw['model']['render']['line_kernel'] == 'keys6'
    del raw['model']['render']['line_kernel']
    path.write_text(yaml.safe_dump(raw))
    with pytest.warns(UserWarning, match="line_kernel"):
        old, _, _ = load_run(run_dir)
    assert old.render_line_kernel == 'tent'


def test_shear_information_increases_with_line_snr():
    """Data-only galaxy-frame shear widths (sigma_g+, sigma_gx) strictly
    decrease as emission-line SNR rises: the line-SNR knob controls the
    kinematic shear information. Fisher-based (likelihood curvature at truth) --
    fast and deterministic, no MCMC. Config P (multi-roll) so the rotational
    component gx is not degenerate with theta_int. No tolerance is tuned; the
    assertion is pure monotonicity (more information never widens a posterior)."""
    spec = EnsembleSpec.from_yaml(P_GSNR_SPEC)
    config = ObservationConfig.from_yaml(REGISTRY / 'canonical_P.yaml')
    truth = scene_truth_defaults(config, spec.fixed)
    truth.update(
        {
            'cosi': 0.5,
            'theta_int': 0.6,
            'g1': 0.0,
            'g2': 0.0,
            'vel.vcirc': 200.0,
            'z': 1.2,
        }
    )
    sub = [
        'g1',
        'g2',
        'cosi',
        'theta_int',
        'vel.vcirc',
        'vel.rscale',
        'Halpha.flux',
        'Halpha.rscale',
        'Halpha.dispersion',
        'F087.rscale',
        'F158.rscale',
    ]
    step = {
        'g1': 0.004,
        'g2': 0.004,
        'cosi': 0.004,
        'theta_int': 0.01,
        'vel.vcirc': 2.0,
        'vel.rscale': 0.01,
        'Halpha.flux': 1.0,
        'Halpha.rscale': 0.004,
        'Halpha.dispersion': 1.0,
        'F087.rscale': 0.004,
        'F158.rscale': 0.004,
    }

    def galaxy_frame_shear_sigmas(line_snr):
        inp = build_fit_inputs(
            truth,
            7,
            spec,
            config,
            band_snrs={b: 100.0 for b in config.bands},
            line_snr=line_snr,
        )
        s = inp.source
        chans = [
            (
                lambda th, o=o, b=b: np.asarray(s.render_broadband(th, o, b)).ravel(),
                float(np.asarray(o.variance)),
            )
            for b, o in inp.image_obs.items()
        ]
        chans += [
            (
                lambda th, o=o: np.asarray(s.render_grism(th, o)).ravel(),
                float(np.asarray(o.variance)),
            )
            for o in inp.grism_obs.values()
        ]
        th0 = {
            **inp.priors.fixed_values,
            **{n: truth[n] for n in inp.priors.sampled_names},
        }

        def fv(th):
            return np.concatenate([f(th) for f, _ in chans])

        var = np.concatenate([np.full(f(th0).size, v) for f, v in chans])
        jac = np.array(
            [
                (fv({**th0, n: th0[n] + step[n]}) - fv({**th0, n: th0[n] - step[n]}))
                / (2 * step[n])
                for n in sub
            ]
        )
        fisher = (jac / var) @ jac.T
        idx = {n: i for i, n in enumerate(sub)}
        # fold in only the NON-shear priors (TF + nuisances) so we isolate the
        # DATA constraint on shear (shear prior OFF)
        prior_prec = np.zeros(len(sub))
        for i, n in enumerate(sub):
            if n in ('g1', 'g2'):
                continue
            p = inp.priors.get_prior(n)
            cls = type(p).__name__
            if cls in ('Gaussian', 'TruncatedNormal'):
                prior_prec[i] = 1.0 / p.sigma**2
            elif cls == 'LogNormal':
                prior_prec[i] = 1.0 / (200.0 * np.log(10.0) * 0.08) ** 2
        cov = np.linalg.inv(fisher + np.diag(prior_prec))
        i1, i2, ti = idx['g1'], idx['g2'], truth['theta_int']
        cov_g = np.array([[cov[i1, i1], cov[i1, i2]], [cov[i2, i1], cov[i2, i2]]])
        c2, s2 = np.cos(2 * ti), np.sin(2 * ti)
        rot = np.array([[c2, s2], [-s2, c2]])
        cov_gal = rot @ cov_g @ rot.T
        return np.sqrt(cov_gal[0, 0]), np.sqrt(cov_gal[1, 1])

    sig = [galaxy_frame_shear_sigmas(ls) for ls in (30.0, 60.0, 120.0)]
    sig_gplus = [x[0] for x in sig]
    sig_gcross = [x[1] for x in sig]
    assert (
        sig_gplus[0] > sig_gplus[1] > sig_gplus[2]
    ), f"sigma_g+ not decreasing: {sig_gplus}"
    assert (
        sig_gcross[0] > sig_gcross[1] > sig_gcross[2]
    ), f"sigma_gx not decreasing: {sig_gcross}"


# ==============================================================================
# PA-stratified MAP starts + dispatch emission
# ==============================================================================


class TestPAStratifiedStarts:
    def test_grid_covers_prior_range(self, dev_spec, canonical_q):
        import dataclasses

        from kl_pipe.ensemble.worker import _pa_stratified_starts

        dev_spec = dataclasses.replace(dev_spec, pa_fit_prior='half_turn')
        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.5,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 200.0,
                'z': 1.2,
            }
        )
        priors = scene_priors(truth, canonical_q, dev_spec)
        starts = _pa_stratified_starts(priors, seed=7, n_pa=4)
        names = list(priors.sampled_names)
        thetas = starts[:, names.index('theta_int')]
        # bin centers of a 4-way split of U(0, pi)
        assert np.allclose(thetas, (np.arange(4) + 0.5) * np.pi / 4)
        # non-theta columns are in-support prior draws
        for i, name in enumerate(names):
            lo, hi = priors.get_prior(name).bounds
            if lo is not None:
                assert (starts[:, i] >= lo).all()
            if hi is not None:
                assert (starts[:, i] <= hi).all()

    def test_n_map_starts_spec_knob(self, tmp_path):
        d = _spec_dict()
        d['fit']['n_map_starts'] = 8
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        assert spec.n_map_starts == 8

    def test_max_tree_depth_spec_knob(self, tmp_path):
        d = _spec_dict()
        assert EnsembleSpec.from_yaml(_write_spec(tmp_path, d)).max_tree_depth == 10
        d['fit']['max_tree_depth'] = 8
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        assert spec.max_tree_depth == 8
        for bad in (0, 13, 8.0):
            d['fit']['max_tree_depth'] = bad
            with pytest.raises(ValueError, match='max_tree_depth'):
                EnsembleSpec.from_yaml(_write_spec(tmp_path, d))


class TestSlurmEmission:
    def test_gpu_packing_script(self, tmp_path):
        from kl_pipe.ensemble.dispatch import emit_slurm_script

        d = _spec_dict()
        d['dispatch'].update(
            {'backend': 'slurm', 'workers_per_node': 8, 'account': 'TEST-ALLOC'}
        )
        spec_path = _write_spec(tmp_path, d)
        run_dir = expand(spec_path, REGISTRY, tmp_path / 'runs')
        script = emit_slurm_script(run_dir).read_text()
        assert '#SBATCH -A TEST-ALLOC' in script
        # 0.75/N (not 0.85/N): headroom for CUDA contexts/kernel modules --
        # 0.85/N OOMed the first packed P ensemble run on GH200
        assert f'XLA_PYTHON_CLIENT_MEM_FRACTION={round(0.75 / 8, 3)}' in script
        assert 'nvidia-cuda-mps-control' in script
        assert 'KLPIPE_PYTHON' in script
        assert 'seq 0 7' in script

    def test_single_worker_no_mem_slice(self, tmp_path):
        from kl_pipe.ensemble.dispatch import emit_slurm_script

        run_dir = expand(DEV_SPEC, REGISTRY, tmp_path / 'runs')
        script = emit_slurm_script(run_dir).read_text()
        assert 'XLA_PYTHON_CLIENT_MEM_FRACTION=' not in script


# ==============================================================================
# Diagnostics
# ==============================================================================


def _write_fake_results(run_dir):
    """Synthetic summary rows: 3 healthy fits + 1 catastrophic."""
    rng = np.random.default_rng(0)
    _, _, manifest = load_run(run_dir)
    for i, (_, row) in enumerate(manifest.iterrows()):
        broken = i == 0
        summary = {
            'fit_id': row['fit_id'],
            'status': 'succeeded',
            'max_rhat': 5.0 if broken else 1.005,
            'min_ess': 2.0 if broken else 800.0,
            'n_divergences': 4000 if broken else 40,
            'divergence_rate': 1.0 if broken else 0.01,
            'mean_accept_prob': 0.85,
            'n_map_starts_converged': 4,
            'precond_condition_number': 100.0,
            'fit_wallclock_s': 100.0,
            'precond_wallclock_s': 5.0,
        }
        for p in ('g1', 'g2', 'cosi', 'theta_int', 'vel.vcirc'):
            std = 0.03 if p.startswith('g') else 0.1
            summary[f'post.{p}.mean'] = row[f'truth.{p}'] + rng.normal(0, std)
            summary[f'post.{p}.std'] = std
            summary[f'post.{p}.median'] = summary[f'post.{p}.mean']
            # gaussian central intervals about the median and the matching rank
            med = summary[f'post.{p}.median']
            for label, z in (
                ('q025', -1.96),
                ('q16', -1.0),
                ('q84', 1.0),
                ('q975', 1.96),
            ):
                summary[f'post.{p}.{label}'] = med + z * std
            from scipy.stats import norm

            summary[f'truth_rank.{p}'] = float(
                norm.cdf((row[f'truth.{p}'] - med) / std)
            )
        summary.update(
            {
                'flag_gate': bool(broken),
                'flag_map_dev': False,
                'flag_chi2_excess': bool(broken),
                'flag_rotation_ambiguous': False,
                'n_flags': 2 if broken else 0,
            }
        )
        pd.DataFrame([summary]).to_parquet(
            run_dir / 'results' / f"{row['fit_id']}.parquet", index=False
        )


class TestDiagnostics:
    def test_tables(self, run_dir):
        from kl_pipe.ensemble.collate import collate_results
        from kl_pipe.ensemble.diagnostics import (
            augment_galaxy_frame,
            pull_table,
            quality_table,
            sigma_eps_table,
        )

        _write_fake_results(run_dir)
        collate_results(run_dir)
        from kl_pipe.ensemble.collate import analysis_table

        table = augment_galaxy_frame(run_dir, analysis_table(run_dir))

        q = quality_table(table)
        assert q['catastrophic'].sum() == 1
        assert q['low_quality'].sum() >= 1
        # the catastrophic fit is always low_quality too
        assert q.loc[q['catastrophic'], 'low_quality'].all()

        pulls = pull_table(table)
        good = pulls[~table['max_rhat'].gt(1.1).values]
        # healthy synthetic fits have pulls of order unity; shear reported in
        # the galaxy frame (g+, gx), not sky-frame g1/g2
        assert np.abs(good[['pull.g_plus', 'pull.g_cross']].values).max() < 5

        sig = sigma_eps_table(run_dir, table)
        excl = sig[sig['gate'] == 'exclude_catastrophic']
        head = excl[excl['axis_step'] == -1]
        assert head['n_fits'].iloc[0] == 3  # catastrophic fit masked
        # no chains saved -> marginal approx; widths are ~0.03 by
        # construction, so sigma_eps must land near 0.03
        assert 0.02 < head['sigma_eps'].iloc[0] < 0.04

    def test_quantile_bins_equal_counts(self):
        from kl_pipe.ensemble.diagnostics import quantile_bins

        vals = pd.Series(np.linspace(0.05, 0.95, 40))
        bins = quantile_bins(vals, n_bins=5)
        assert sorted(bins.unique()) == [0, 1, 2, 3, 4]
        assert bins.value_counts().nunique() == 1  # equal-count bins
        # monotone: higher values land in higher bins
        assert (bins.sort_index().diff().dropna() >= 0).all()

    def test_quantile_bins_fewer_uniques_than_bins(self):
        from kl_pipe.ensemble.diagnostics import quantile_bins

        vals = pd.Series([0.2, 0.2, 0.8])
        bins = quantile_bins(vals, n_bins=5)
        assert bins.nunique() <= 2

    def test_resolve_plot_axis_degenerate_catalog(self):
        from kl_pipe.ensemble.diagnostics import resolve_plot_axis

        # catalog-mode manifest: single placeholder cosi_bin, continuous cosi
        table = pd.DataFrame(
            {
                'cosi_bin': 0,
                'truth.cosi': np.linspace(0.05, 0.95, 20),
            }
        )
        out, group_col, label = resolve_plot_axis(
            table, 'cosi_bin', 'truth.cosi', 'cos i (bin center)'
        )
        assert group_col == 'axis_qbin'
        assert out['axis_qbin'].nunique() == 5
        assert label == 'cos i (bin mean)'
        # sweep-mode table with a real grid is untouched
        sweep = pd.DataFrame(
            {'cosi_bin': [0, 0, 1, 1], 'truth.cosi': [0.2, 0.2, 0.8, 0.8]}
        )
        out2, group_col2, label2 = resolve_plot_axis(
            sweep, 'cosi_bin', 'truth.cosi', 'cos i (bin center)'
        )
        assert group_col2 == 'cosi_bin'
        assert 'axis_qbin' not in out2.columns

    def test_sigma_eps_axis_value_is_bin_mean(self, run_dir):
        from kl_pipe.ensemble.collate import analysis_table, collate_results
        from kl_pipe.ensemble.diagnostics import (
            augment_galaxy_frame,
            quantile_bins,
            sigma_eps_table,
        )

        _write_fake_results(run_dir)
        collate_results(run_dir)
        table = augment_galaxy_frame(run_dir, analysis_table(run_dir))
        table = table.copy()
        table['axis_qbin'] = quantile_bins(table['truth.cosi'], n_bins=2)
        sig = sigma_eps_table(run_dir, table, 'axis_qbin', 'truth.cosi')
        excl = sig[(sig['gate'] == 'exclude_catastrophic') & (sig['axis_step'] >= 0)]
        for _, r in excl.iterrows():
            members = table[table['axis_qbin'] == r['axis_step']]
            # catastrophic fit is masked from the gate, so recompute on the
            # kept members only
            kept = members[members['max_rhat'] <= 1.1]
            assert r['axis_value'] == pytest.approx(kept['truth.cosi'].mean())

    def test_dual_convention_galaxy_frame_columns(self, run_dir):
        from kl_pipe.coordinates import rotate_to_galaxy_frame
        from kl_pipe.ensemble.collate import analysis_table, collate_results
        from kl_pipe.ensemble.diagnostics import augment_galaxy_frame

        _write_fake_results(run_dir)
        collate_results(run_dir)
        t = augment_galaxy_frame(run_dir, analysis_table(run_dir))
        for c in (
            'post.g_plus_truth_pa.mean',
            'post.g_cross_truth_pa.std',
            'truth.g_plus_truth_pa',
        ):
            assert c in t.columns
        # truth values identical under either rotation convention
        assert (t['truth.g_plus_truth_pa'] == t['truth.g_plus']).all()
        # no chains saved: truth-PA mean must equal the exact rotation of the
        # posterior-mean shear by the truth PA
        gpm, gxm = rotate_to_galaxy_frame(
            t['post.g1.mean'].to_numpy(),
            t['post.g2.mean'].to_numpy(),
            t['truth.theta_int'].to_numpy(),
        )
        np.testing.assert_allclose(t['post.g_plus_truth_pa.mean'], gpm, rtol=1e-12)
        np.testing.assert_allclose(t['post.g_cross_truth_pa.mean'], gxm, rtol=1e-12)

    def test_pull_table_covers_both_conventions(self, run_dir):
        from kl_pipe.ensemble.collate import analysis_table, collate_results
        from kl_pipe.ensemble.diagnostics import augment_galaxy_frame, pull_table

        _write_fake_results(run_dir)
        collate_results(run_dir)
        t = augment_galaxy_frame(run_dir, analysis_table(run_dir))
        pulls = pull_table(t)
        assert 'pull.g_plus' in pulls.columns
        assert 'pull.g_plus_truth_pa' in pulls.columns
        assert np.isfinite(pulls['pull.g_plus_truth_pa']).all()


# ==============================================================================
# Full-circle position-angle fit prior
# ==============================================================================


class TestPAFitPrior:
    def test_spec_knob_default_and_validation(self, dev_spec, tmp_path):
        import dataclasses

        assert dev_spec.pa_fit_prior == 'full_circle'
        d = _spec_dict()
        d['fit']['pa_prior'] = 'half_turn'
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        assert spec.pa_fit_prior == 'half_turn'
        with pytest.raises(ValueError, match="pa_prior"):
            dataclasses.replace(dev_spec, pa_fit_prior='wrapped')

    def test_scene_prior_full_circle(self, dev_spec, canonical_q):
        import dataclasses

        from kl_pipe.priors import CircularUniform

        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.6,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 210.0,
                'z': 1.3,
            }
        )
        base = scene_priors(
            truth, canonical_q, dataclasses.replace(dev_spec, pa_fit_prior='half_turn')
        )
        assert base.get_prior('theta_int').bounds == (0.0, np.pi)
        full = scene_priors(truth, canonical_q, dev_spec)
        th = full.get_prior('theta_int')
        assert isinstance(th, CircularUniform)
        assert np.isclose(th.period, 2 * np.pi)
        assert th.bounds == (None, None)
        # every other prior is untouched
        base_d, full_d = base.describe(), full.describe()
        assert set(base_d) == set(full_d)
        for name in base_d:
            if name != 'theta_int':
                assert base_d[name] == full_d[name], name
        assert full_d['theta_int']['dist'] == 'circular_uniform'

    def test_cosi_fit_prior_range_knob(self, dev_spec, canonical_q, tmp_path):
        import dataclasses

        assert dev_spec.cosi_fit_prior_range is None
        gen = dev_spec.generating_cosi_range()
        assert gen is not None
        d = _spec_dict()
        d['fit']['cosi_prior_range'] = [0.02, 1.0]
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        assert spec.cosi_fit_prior_range == (0.02, 1.0)
        assert spec.resolve_defaults(d)['fit']['cosi_prior_range'] == [0.02, 1.0]
        for bad in ((0.0, 1.0), (0.5, 0.5), (0.02, 1.1)):
            with pytest.raises(ValueError, match="0 < lo < hi <= 1"):
                dataclasses.replace(dev_spec, cosi_fit_prior_range=bad)
        # must contain the generating range
        with pytest.raises(ValueError, match="contain the generating"):
            dataclasses.replace(
                dev_spec, cosi_fit_prior_range=(gen[0] + 0.01, min(1.0, gen[1] + 0.02))
            )
        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.6,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 210.0,
                'z': 1.3,
            }
        )
        base = scene_priors(truth, canonical_q, dev_spec)
        assert base.get_prior('cosi').bounds == gen
        wide = scene_priors(truth, canonical_q, spec)
        assert wide.get_prior('cosi').bounds == (0.02, 1.0)
        base_d, wide_d = base.describe(), wide.describe()
        assert set(base_d) == set(wide_d)
        for name in base_d:
            if name != 'cosi':
                assert base_d[name] == wide_d[name], name

    def test_pa_starts_cover_full_circle(self, dev_spec, canonical_q):
        import dataclasses

        from kl_pipe.ensemble.worker import _pa_stratified_starts

        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.5,
                'theta_int': 1.0,
                'g1': 0.05,
                'g2': 0.05,
                'vel.vcirc': 200.0,
                'z': 1.2,
            }
        )
        priors = scene_priors(truth, canonical_q, dev_spec)
        starts = _pa_stratified_starts(priors, seed=7, n_pa=4)
        names = list(priors.sampled_names)
        thetas = starts[:, names.index('theta_int')]
        # 4 starts per half turn: every isophote orientation in both rotation directions
        assert starts.shape[0] == 8
        assert np.allclose(thetas, (np.arange(8) + 0.5) * np.pi / 4)
        assert np.allclose(np.sort(np.mod(thetas[4:], np.pi)), np.sort(thetas[:4]))
        for i, name in enumerate(names):
            lo, hi = priors.get_prior(name).bounds
            if lo is not None:
                assert (starts[:, i] >= lo).all()
            if hi is not None:
                assert (starts[:, i] <= hi).all()

    def test_pa_flip_margin(self):
        from kl_pipe.ensemble.worker import _pa_flip_margin
        from kl_pipe.priors import CircularUniform, PriorDict
        from kl_pipe.sampling.task import LaplacePreconditioner

        names = ['cosi', 'theta_int']
        circ = PriorDict({'cosi': Uniform(0.0, 1.0), 'theta_int': CircularUniform()})
        pre = LaplacePreconditioner(
            map_point=np.array([0.5, 0.2]),
            inverse_mass_matrix=np.eye(2),
            n_starts_converged=3,
            condition_number=1.0,
            start_map_points=np.array([[0.5, 0.25], [0.5, 3.4], [0.5, 3.0]]),
            start_neg_logposts=np.array([10.0, 18.0, 15.0]),
        )
        # best counter-rotating start (theta within pi/2 of MAP + pi) is 15 vs MAP 10
        assert np.isclose(_pa_flip_margin(pre, names, circ), 5.0)
        # no start in the flipped basin
        pre_none = LaplacePreconditioner(
            map_point=np.array([0.5, 0.2]),
            inverse_mass_matrix=np.eye(2),
            n_starts_converged=2,
            condition_number=1.0,
            start_map_points=np.array([[0.5, 0.25], [0.5, 0.9]]),
            start_neg_logposts=np.array([10.0, 12.0]),
        )
        assert _pa_flip_margin(pre_none, names, circ) == np.inf
        # half-turn prior: margin undefined
        half = PriorDict({'cosi': Uniform(0.0, 1.0), 'theta_int': Uniform(0.0, np.pi)})
        assert np.isnan(_pa_flip_margin(pre, names, half))
        # preconditioner without start records
        bare = LaplacePreconditioner(
            map_point=np.array([0.5, 0.2]),
            inverse_mass_matrix=np.eye(2),
            n_starts_converged=1,
            condition_number=1.0,
        )
        assert np.isnan(_pa_flip_margin(bare, names, circ))


# ==============================================================================
# Fit-initialization toolkit knobs (fit.map_*, fit.eig_floor*, fit.chain_init)
# ==============================================================================


class TestInitializationSpecKnobs:
    def test_defaults_are_the_robust_procedure(self, tmp_path):
        # defaults = the cosmos25_bank32 A/B winners: bounded MAP + 8-step
        # polish of 3 basins (988356), prior-unit floor 0.5 (988824), the two
        # together (990891, the matched reference); moment starts stayed
        # opt-in (did not change the basin reached) and chain_init map_basins
        # was refuted on the legacy search (988826)
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, _spec_dict()))
        assert spec.map_moment_starts is False
        assert spec.map_bounded is True
        assert spec.map_polish_steps == 8 and spec.map_polish_basins == 3
        assert spec.eig_floor_mode == 'prior' and spec.eig_floor is None
        assert spec.chain_init == 'map_jitter'
        assert spec.chain_init_max_margin == 20.0
        from kl_pipe.sampling.initialization import InitConfig

        cfg = InitConfig.from_spec(spec)
        assert cfg == InitConfig(n_map_starts=spec.n_map_starts)
        assert cfg.floor.mode == 'prior' and cfg.floor.value == 0.5

    def test_knobs_parse(self, tmp_path):
        d = _spec_dict()
        d['fit'].update(
            {
                'map_moment_starts': True,
                'map_bounded': True,
                'map_polish_steps': 8,
                'map_polish_basins': 3,
                'eig_floor_mode': 'prior',
                'eig_floor': 0.5,
                'chain_init': 'map_basins',
                'chain_init_max_margin': 10.0,
            }
        )
        spec = EnsembleSpec.from_yaml(_write_spec(tmp_path, d))
        assert spec.map_moment_starts and spec.map_bounded
        assert spec.map_polish_steps == 8 and spec.map_polish_basins == 3
        assert spec.eig_floor_mode == 'prior' and spec.eig_floor == 0.5
        assert spec.chain_init == 'map_basins'
        assert spec.chain_init_max_margin == 10.0

    @pytest.mark.parametrize(
        'key, bad',
        [
            ('eig_floor_mode', 'bogus'),
            ('eig_floor', -1.0),
            ('chain_init', 'bogus'),
            ('chain_init_max_margin', 0.0),
            ('map_moment_starts', 'yes'),
            ('map_bounded', 1),
            ('map_polish_steps', -1),
            ('map_polish_basins', 0),
            ('map_polish_steps', 2.0),
        ],
    )
    def test_invalid_knobs_rejected(self, tmp_path, key, bad):
        d = _spec_dict()
        d['fit'][key] = bad
        with pytest.raises(ValueError, match=key):
            EnsembleSpec.from_yaml(_write_spec(tmp_path, d))


class TestWorkerStartAssembly:
    def _task_and_inputs(self, dev_spec, canonical_q):
        truth = scene_truth_defaults(canonical_q, dev_spec.fixed)
        truth.update(
            {
                'cosi': 0.5,
                'theta_int': 1.0,
                'g1': 0.02,
                'g2': -0.01,
                'vel.vcirc': 200.0,
                'z': 1.2,
            }
        )
        inputs = build_fit_inputs(
            truth,
            12345,
            dev_spec,
            canonical_q,
            band_snrs={b: 100.0 for b in canonical_q.bands},
            line_snr=40.0,
        )
        from kl_pipe.sampling import InferenceTask

        task = InferenceTask.from_obs(
            inputs.source,
            inputs.priors,
            image_obs=inputs.image_obs,
            grism_obs=inputs.grism_obs,
        )
        return task, inputs, truth

    def test_families_without_moments(self, dev_spec, canonical_q):
        from kl_pipe.sampling.initialization import InitConfig, Initializer

        task, inputs, _ = self._task_and_inputs(dev_spec, canonical_q)
        init = Initializer(
            task, InitConfig.from_spec(dev_spec), seed=7, image_obs=inputs.image_obs
        )
        starts = init.starts()
        fam = starts.families()
        assert fam['prior'] == dev_spec.n_map_starts
        assert fam['pa_stratified'] == 2 * init.config.n_pa_starts
        assert 'moments' not in fam
        assert init.moment_starts_ok is None

    def test_moment_starts_land_near_truth(self, dev_spec, canonical_q):
        """Moment starts read the truth off the (SNR 100) mock stamps: size
        within 25%, centroid within a pixel, both PA directions covered."""
        from kl_pipe.sampling.initialization import InitConfig, Initializer

        task, inputs, truth = self._task_and_inputs(dev_spec, canonical_q)
        init = Initializer(
            task,
            InitConfig.from_spec(dev_spec, map_moment_starts=True),
            seed=7,
            image_obs=inputs.image_obs,
        )
        starts = init.starts()
        assert init.moment_starts_ok is True
        assert starts.families()['moments'] == 2
        names = list(task.sampled_names)
        rows = starts.points[[i for i, l in enumerate(starts.labels) if l == 'moments']]
        band = canonical_q.bands[0]
        pix = canonical_q.pixel_scale_arcsec
        assert abs(rows[0, names.index(f'{band}.x0')] - truth[f'{band}.x0']) < pix
        assert abs(rows[0, names.index(f'{band}.y0')] - truth[f'{band}.y0']) < pix
        assert (
            abs(rows[0, names.index(f'{band}.rscale')] / truth[f'{band}.rscale'] - 1.0)
            < 0.25
        )
        th = rows[:, names.index('theta_int')]
        assert abs(abs(th[0] - th[1]) - np.pi) < 1e-9

    def test_git_commit_label_format(self):
        import re

        from kl_pipe.ensemble.expander import git_commit_label

        label = git_commit_label()
        assert label == 'unknown' or re.fullmatch(r'[0-9a-f]{9}(-dirty)?', label)

    def test_initialization_columns(self):
        from kl_pipe.sampling.initialization import initialization_columns
        from kl_pipe.sampling.task import LaplacePreconditioner

        pre = LaplacePreconditioner(
            map_point=np.zeros(2),
            inverse_mass_matrix=np.eye(2),
            n_starts_converged=3,
            condition_number=1.0,
            start_labels=['prior', 'moments', 'prior'],
            start_neg_logposts=np.array([5.0, 1.0, 9.0]),
            basin_points=np.zeros((2, 2)),
            basin_neg_logposts=np.array([1.0, 5.0]),
            n_floored_eigenvalues=2,
            eig_floor_mode='prior',
            map_grad_norm=1e-4,
            map_min_eigenvalue=0.7,
            polish_gain=3.5,
        )
        summary = initialization_columns(pre, True, 'map_basins')
        assert summary['map_n_basins'] == 2
        assert summary['map_basin_margin'] == 4.0
        assert summary['map_winning_start'] == 'moments'
        assert summary['map_moment_starts_ok'] == 'yes'
        assert summary['precond_n_floored_eigenvalues'] == 2
        assert summary['precond_eig_floor_mode'] == 'prior'
        assert summary['map_grad_norm'] == 1e-4
        assert summary['map_polish_gain'] == 3.5
        assert summary['chain_init'] == 'map_basins'
        pre.basin_neg_logposts = np.array([1.0])
        single = initialization_columns(pre, None, 'map_jitter')
        assert single['map_basin_margin'] == np.inf
        assert single['map_moment_starts_ok'] == 'n/a'
        assert single['chain_init'] == 'map_jitter'
        # a reused preconditioner without records (escalation retry path)
        bare = initialization_columns(None, None, 'map_jitter')
        assert bare['map_n_basins'] == -1 and bare['map_winning_start'] == ''
        assert np.isnan(bare['map_basin_margin'])


# ==============================================================================
# Quality columns: intervals, ranks, flags, coverage, timeline
# ==============================================================================


class TestQualityColumns:
    def test_interval_and_rank_columns_exact(self):
        from kl_pipe.ensemble.quality import posterior_interval_columns

        n = 1001
        grid = np.linspace(0.0, 1.0, n)
        # theta straddles the 2 pi cut: half the draws just below, half just above
        theta = np.mod(6.2 + 0.2 * grid, 2 * np.pi)
        samples = np.column_stack([grid, theta])
        cols = posterior_interval_columns(
            samples, ['a', 'theta_int'], truth={'a': 0.3, 'theta_int': 6.25}
        )
        # quantiles of an evenly spaced grid are the quantile levels themselves
        assert cols['post.a.q025'] == pytest.approx(0.025)
        assert cols['post.a.q16'] == pytest.approx(0.16)
        assert cols['post.a.q84'] == pytest.approx(0.84)
        assert cols['post.a.q975'] == pytest.approx(0.975)
        assert cols['truth_rank.a'] == pytest.approx(300 / n)
        # the periodic parameter is read on one contiguous branch whose median
        # (6.3 mod 2 pi) lies in [0, 2 pi): the lower half sits below zero
        assert cols['post.theta_int.q16'] == pytest.approx(6.2 + 0.2 * 0.16 - 2 * np.pi)
        assert cols['post.theta_int.q84'] == pytest.approx(6.2 + 0.2 * 0.84 - 2 * np.pi)
        assert cols['truth_rank.theta_int'] == pytest.approx(250 / n)
        # the same truth on another branch gives the same rank
        other = posterior_interval_columns(
            samples, ['a', 'theta_int'], truth={'theta_int': 6.25 - 2 * np.pi}
        )
        assert other['truth_rank.theta_int'] == pytest.approx(250 / n)
        assert 'truth_rank.a' not in other
        with pytest.raises(ValueError, match='n_draws'):
            posterior_interval_columns(samples[:, :1], ['a', 'b'])

    def test_quality_flags(self):
        from kl_pipe.ensemble.quality import FLAG_COLUMNS, quality_flags

        healthy = {
            'max_rhat': 1.02,
            'min_ess': 180.0,
            'map_postmean_max_dev': 1.1,
            'postmean_chi2': 6100.0,
            'n_data': 6000,
            'map_pa_flip_margin': 17.0,
        }
        f = quality_flags(healthy, rhat_max=1.05, ess_min=50.0)
        assert all(f[c] is False for c in FLAG_COLUMNS)
        assert f['n_flags'] == 0
        # sqrt(2 * 6000) = 109.5; 5 sigma = 548 above n_data fires the chi2 flag
        cases = {
            'flag_gate': {'max_rhat': 1.06},
            'flag_map_dev': {'map_postmean_max_dev': 24.7},
            'flag_chi2_excess': {'postmean_chi2': 6000.0 + 600.0},
            'flag_rotation_ambiguous': {'map_pa_flip_margin': 0.14},
        }
        for flag, change in cases.items():
            f = quality_flags({**healthy, **change}, rhat_max=1.05, ess_min=50.0)
            assert f[flag] is True, flag
            assert f['n_flags'] == 1, flag
            assert all(f[c] is False for c in FLAG_COLUMNS if c != flag), flag
        # ESS gate and a chi2 excess just below 5 sigma
        f = quality_flags({**healthy, 'min_ess': 9.0}, rhat_max=1.05, ess_min=50.0)
        assert f['flag_gate'] is True
        f = quality_flags(
            {**healthy, 'postmean_chi2': 6000.0 + 500.0}, rhat_max=1.05, ess_min=50.0
        )
        assert f['flag_chi2_excess'] is False
        # absent or non-finite evidence never flags
        f = quality_flags({'max_rhat': 1.0, 'min_ess': 500.0}, 1.05, 50.0)
        assert f['n_flags'] == 0
        f = quality_flags(
            {**healthy, 'map_pa_flip_margin': np.inf, 'map_postmean_max_dev': np.nan},
            1.05,
            50.0,
        )
        assert f['n_flags'] == 0

    def test_coverage_table_exact(self):
        from kl_pipe.ensemble.diagnostics import coverage_table

        n = 10
        t = pd.DataFrame(
            {
                'fit_id': [f'f{i}' for i in range(n)],
                'cosi_bin': [0] * 5 + [1] * 5,
                'truth.cosi': np.linspace(0.1, 0.9, n),
                'post.a.median': 0.0,
                'post.a.q16': -1.0,
                'post.a.q84': 1.0,
                'post.a.q025': -2.0,
                'post.a.q975': 2.0,
                # 6 inside the 68% interval, 2 more inside 95%, 2 outside
                'truth.a': [0.0, 0.5, -0.5, 1.0, -1.0, 0.9, 1.5, -1.5, 3.0, -3.0],
                # periodic: median just above 0, truth just below 2 pi
                'post.theta_int.median': 0.1,
                'post.theta_int.q16': 0.1 - 0.2,
                'post.theta_int.q84': 0.1 + 0.2,
                'post.theta_int.q025': 0.1 - 0.4,
                'post.theta_int.q975': 0.1 + 0.4,
                'truth.theta_int': [2 * np.pi - 0.05] * 5 + [0.1 + np.pi] * 5,
            }
        )
        cov = coverage_table(t, params=('a', 'theta_int', 'g1'))
        assert set(cov['param']) == {'a', 'theta_int'}  # g1 has no columns
        a_all = cov[(cov['param'] == 'a') & (cov['axis_step'] == -1)].iloc[0]
        assert a_all['n_fits'] == n
        assert a_all['frac68'] == pytest.approx(0.6)
        assert a_all['frac95'] == pytest.approx(0.8)
        assert a_all['err68'] == pytest.approx(np.sqrt(0.6 * 0.4 / n))
        a_bin0 = cov[(cov['param'] == 'a') & (cov['axis_step'] == 0)].iloc[0]
        assert a_bin0['frac68'] == pytest.approx(1.0)
        assert a_bin0['err68'] == 0.0
        th = cov[(cov['param'] == 'theta_int') & (cov['axis_step'] == -1)].iloc[0]
        # first bin: wrapped residual -0.15, inside both intervals; second bin:
        # the counter-rotating truth (pi away) is outside both
        assert th['frac68'] == pytest.approx(0.5)
        assert th['frac95'] == pytest.approx(0.5)

    def test_flags_table(self):
        from kl_pipe.ensemble.diagnostics import flags_table

        t = pd.DataFrame(
            {
                'fit_id': ['a', 'b', 'c'],
                'truth.cosi': [0.1, 0.5, 0.9],
                'flag_gate': [False, True, False],
                'flag_map_dev': [False, False, False],
                'flag_chi2_excess': [False, True, False],
                'flag_rotation_ambiguous': [True, False, False],
            }
        )
        f = flags_table(t)
        assert f['fit_id'].tolist() == ['a', 'b']
        assert f['flags'].tolist() == ['rotation_ambiguous', 'gate,chi2_excess']
        assert len(flags_table(t[['fit_id', 'truth.cosi']])) == 0

    def test_draws_per_fit(self, dev_spec):
        import dataclasses

        from kl_pipe.ensemble.quality import draws_per_fit
        from kl_pipe.ensemble.spec import EscalationSpec

        spec = dataclasses.replace(
            dev_spec,
            n_chains=4,
            n_samples=300,
            escalation=EscalationSpec(enabled=True, n_samples=1000, continue_block=300),
        )
        t = pd.DataFrame(
            {
                'escalation_mode': ['', 'restart', 'continue', None],
                'escalation_n_blocks': [0, 0, 2, 0],
            }
        )
        d = draws_per_fit(t, spec)
        assert d.tolist() == [1200.0, 4000.0, 1200.0 + 2 * 1200.0, 1200.0]
        assert draws_per_fit(pd.DataFrame({'x': [1, 2]}), spec).tolist() == [
            1200.0,
            1200.0,
        ]

    def test_worker_timeline(self, run_dir, tmp_path):
        from kl_pipe.ensemble.diagnostics import (
            plot_worker_timeline,
            worker_timeline_table,
        )

        _, _, manifest = load_run(run_dir)
        ids = manifest['fit_id'].tolist()
        assert plot_worker_timeline(run_dir, tmp_path) is None  # nothing claimed
        ledger.try_claim(run_dir, ids[0])
        ledger.mark_done(run_dir, ids[0])
        ledger.try_claim(run_dir, ids[1])
        ledger.mark_done(run_dir, ids[1])
        ledger.try_claim(run_dir, ids[2])  # claimed, never finished: omitted
        tl = worker_timeline_table(run_dir)
        assert sorted(tl['fit_id']) == sorted(ids[:2])
        assert (tl['end'] >= tl['start']).all()
        assert tl['worker'].nunique() == 1  # one process claimed both
        path = plot_worker_timeline(run_dir, tmp_path)
        assert path is not None and path.exists() and path.stat().st_size > 0

    def test_rank_hist_and_coverage_from_fake_results(self, run_dir, tmp_path):
        from kl_pipe.ensemble.collate import analysis_table, collate_results
        from kl_pipe.ensemble.diagnostics import (
            augment_galaxy_frame,
            coverage_table,
            flags_table,
            plot_quality_vs_cosi,
            plot_rank_hist,
        )
        from kl_pipe.ensemble.quality import draws_per_fit

        _write_fake_results(run_dir)
        collate_results(run_dir)
        spec, _, _ = load_run(run_dir)
        table = augment_galaxy_frame(run_dir, analysis_table(run_dir))
        cov = coverage_table(table)
        assert set(cov['param']) == {'cosi', 'theta_int', 'g1', 'g2', 'vel.vcirc'}
        assert (cov['n_fits'] <= 4).all()
        assert cov['frac68'].between(0, 1).all()
        flags = flags_table(table)
        assert len(flags) == 1 and flags['flags'].iloc[0] == 'gate,chi2_excess'
        paths = plot_rank_hist(table, tmp_path)
        assert len(paths) == 5 and all(p.exists() for p in paths)
        out = plot_quality_vs_cosi(table, tmp_path, draws=draws_per_fit(table, spec))
        assert out.exists()
