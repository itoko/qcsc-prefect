"""Flow parameters: the source's defaults, unknown and not-yet-ported keys refused."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from rhf_sqd.flow_params import (
    CircuitParameters,
    DEParameters,
    FlowParameters,
    ReferenceParameters,
    SamplerParameters,
)


def test_defaults_are_the_source_defaults():
    fp = FlowParameters(fcidump="x.fcidump")
    assert (fp.sqd_dim, fp.n_recovery_steps, fp.n_batches, fp.random_seed) == (1_000_000, 1, 1, 24)
    assert fp.sampler.shots == 100_000
    c = fp.circ_params
    assert (c.n_lucj_layers, c.use_reset_mitigation, c.optimization_level) == (2, True, 3)
    assert (c.sabre_max_iterations, c.sabre_swap_trials, c.sabre_layout_trials) == (8, 10, 1024)
    assert (c.ab_stride, c.ucj_optimize) == (4, True)
    d = fp.de_params
    assert (d.num_walkers, d.iterations, d.randomization_factor, d.fxc, d.cr_prob) == (
        4,
        1,
        0.2,
        0.6,
        0.9,
    )
    assert fp.reference.ccsd_max_cycle == 200
    assert fp.quantum_source == "rhf-sqd-random"
    assert fp.solver_block_ref == "sbd_solver_job/sbd-rhf-solver"
    assert fp.allocation is None
    assert (fp.sampler.saved_samples, fp.sampler.allow_pool_mismatch) == ([], False)
    assert fp.checkpoint_dir is None


def test_fcidump_is_required():
    with pytest.raises(ValidationError, match="fcidump"):
        FlowParameters()


@pytest.mark.parametrize(
    "model, field",
    [
        (FlowParameters, "seed_cisd"),
        (FlowParameters, "hci_boost"),
        (FlowParameters, "oo_grad_tol"),
        (FlowParameters, "oo_method"),
        (CircuitParameters, "use_error_aware_layout"),
        (CircuitParameters, "measure_flip"),
        (SamplerParameters, "n_shot_batches"),
        (DEParameters, "num_walker"),  # misspelled
        (ReferenceParameters, "af_groups"),  # UHF only
    ],
)
def test_unknown_and_deferred_keys_are_rejected(model, field):
    kwargs = {"fcidump": "x.fcidump"} if model is FlowParameters else {}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model(**kwargs, **{field: 1})


def test_json_round_trip():
    fp = FlowParameters(fcidump="x", sampler={"shots": 7}, de_params={"iterations": 3})
    assert FlowParameters.model_validate_json(fp.model_dump_json()) == fp
