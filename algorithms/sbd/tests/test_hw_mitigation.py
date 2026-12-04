"""Tests for the opt-in hardware error reduction (sbd/hw_mitigation.py).

On the workflow's LUCJ circuit (sbd.lucj.create_lucj_circuit, alpha c = qubit c, beta c = qubit norb + c):
  * split_2q_target keeps rzz only on the on-site edges when cz is better on the same-spin edges
  * prune_broken_edges / broken_2q_gates
  * transpile_fixed_layout keeps the given layout; measure flip + flip_bitarray give back the same
    distribution and leave the reset-mitigation test register alone
  * measure flip is applied only when the HF state has more 1s than 0s
  * prepare_isa / CircuitParameters checks, and DD skip_reset_qubits surviving the sampler schema
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import ffsim
import numpy as np
import pytest
from pydantic import ValidationError
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap, InstructionProperties

from sbd import hw_mitigation as hw
from sbd.flow_params import CircuitParameters
from sbd.lucj import create_lucj_circuit

NORB = 4


def _circuit(nelec=(3, 3), use_reset_mitigation=True, seed=1):
    aa = [(p, p + 1) for p in range(NORB - 1)]
    ab = [(p, p) for p in range(NORB)]
    n = ffsim.UCJOpSpinBalanced.n_params(NORB, 1, interaction_pairs=(aa, ab), with_final_orbital_rotation=True)
    params = 0.3 * np.random.default_rng(seed).standard_normal(n)
    ep = SimpleNamespace(num_orbitals=NORB, num_electrons=nelec, unrestricted=False)
    return create_lucj_circuit.fn(ucj_parameter=params, elec_props=ep, aa_indices=aa, ab_indices=ab,
                                  n_lucj_layers=1, use_reset_mitigation=use_reset_mitigation)


def _ladder_backend():
    """Two lines (alpha column and beta column) joined by rungs: alpha c = qubit c, beta c = NORB + c."""
    n = 2 * NORB
    edges = [(c, c + 1) for c in range(NORB - 1)] + [(NORB + c, NORB + c + 1) for c in range(NORB - 1)]
    edges += [(c, NORB + c) for c in range(NORB)]
    cm = CouplingMap([list(e) for e in edges] + [[b, a] for a, b in edges])
    # control_flow=True: like the device targets, with if_else etc. registered for all qubits
    return GenericBackendV2(num_qubits=n, basis_gates=["cz", "rzz", "rx", "id", "rz", "sx", "x"], coupling_map=cm,
                            seed=3, control_flow=True)


def test_split_2q_target_uses_cz_on_same_spin_edges():
    be = _ladder_backend()
    t = be.target
    for q in list(t["cz"]):
        t.update_instruction_properties("cz", q, InstructionProperties(error=0.002, duration=6.8e-8))
    for q in list(t["rzz"]):
        t.update_instruction_properties("rzz", q, InstructionProperties(error=0.003, duration=6.8e-8))
    phys = list(range(2 * NORB))
    new, stats = hw.split_2q_target(t, phys, NORB)
    assert stats["line_cz"] > 0 and stats["line_rzz"] == 0 and stats["onsite_rzz"] > 0
    isa = hw.transpile_fixed_layout(_circuit(), new, phys, 3, keep_vf2post=False)
    onsite = {tuple(sorted((c, NORB + c))) for c in range(NORB)}
    n_rzz = 0
    for inst in isa.data:
        if inst.operation.name == "rzz":
            n_rzz += 1
            assert tuple(sorted(isa.find_bit(x).index for x in inst.qubits)) in onsite
    assert n_rzz > 0


def test_split_2q_target_needs_rzz():
    be = GenericBackendV2(num_qubits=2 * NORB, basis_gates=["cz", "rz", "sx", "x"], seed=3)
    with pytest.raises(ValueError, match="rzz"):
        hw.split_2q_target(be.target, list(range(2 * NORB)), NORB)


def test_prune_broken_edges_and_check():
    from qiskit import QuantumCircuit

    cm = CouplingMap([[0, 1], [1, 0], [1, 2], [2, 1], [0, 2], [2, 0]])
    be = GenericBackendV2(num_qubits=3, basis_gates=["cz", "rz", "sx", "x"], coupling_map=cm, seed=5,
                          control_flow=True)
    t = be.target
    for q in list(t["cz"]):
        t.update_instruction_properties("cz", q, InstructionProperties(error=1.0 if set(q) == {0, 1} else 0.002))
    new, n = hw.prune_broken_edges(t)
    assert n == 2 and (0, 1) not in new["cz"] and (1, 2) in new["cz"]
    qc = QuantumCircuit(3)
    qc.cz(0, 1)
    qc.measure_all()
    isa = hw.transpile_fixed_layout(qc, t, [0, 1, 2], 1, keep_vf2post=False)
    assert hw.broken_2q_gates(isa, t) == 0          # routed through qubit 2, not over (0, 1)


@pytest.mark.parametrize("fractional", [True, False])
def test_fixed_layout_and_measure_flip_round_trip(fractional):
    from qiskit_aer.primitives import SamplerV2

    n = 2 * NORB
    basis = ["cz", "id", "rz", "sx", "x"] + (["rzz", "rx"] if fractional else [])
    be = GenericBackendV2(num_qubits=n + 2, basis_gates=basis, coupling_map=CouplingMap.from_line(n + 2), seed=1)
    phys = list(range(2, n + 2))[::-1]
    isa = hw.transpile_fixed_layout(_circuit(), be.target, phys, 3, keep_vf2post=False)
    assert [int(x) for x in isa.layout.initial_index_layout(filter_ancillas=True)[:n]] == phys
    flipped = hw.add_measure_flip(isa)
    assert flipped.count_ops().get("x", 0) == isa.count_ops().get("x", 0) + n
    run = lambda c: SamplerV2(seed=11).run([c], shots=20000).result()[0]   # noqa: E731
    r0, r1 = run(isa), run(flipped)
    assert r1.data.test.bitcount().max() == 0          # the reset-mitigation register is not flipped
    c0 = r0.data.meas.get_counts()
    c1 = hw.flip_bitarray(r1.data.meas).get_counts()
    tv = 0.5 * sum(abs(c0.get(k, 0) - c1.get(k, 0)) for k in set(c0) | set(c1)) / 20000
    assert tv < 0.03


@pytest.mark.parametrize("nelec, expect", [((3, 3), True), ((2, 2), False), ((1, 1), False), ((3, 2), True)])
def test_measure_flip_only_when_hf_has_more_ones(nelec, expect):
    isa = _circuit(nelec=nelec)
    out, flipped = hw.apply_measure_flip(isa, CircuitParameters(measure_flip=True), NORB, nelec)
    assert flipped is expect
    assert (out is not isa) is expect
    out, flipped = hw.apply_measure_flip(isa, CircuitParameters(), NORB, nelec)     # default off
    assert out is isa and not flipped


def test_prepare_isa_keeps_layout_and_checks(tmp_path):
    be = _ladder_backend()
    phys = list(range(2 * NORB))[::-1]
    lay = tmp_path / "layout.json"
    lay.write_text(json.dumps({"physical": phys, "method": "manual"}))
    isa = hw.prepare_isa(_circuit(), be.target, CircuitParameters(fixed_layout_file=str(lay), gate_split=True), NORB)
    assert [int(x) for x in isa.layout.initial_index_layout(filter_ancillas=True)[: 2 * NORB]] == phys
    bad = tmp_path / "short.json"
    bad.write_text(json.dumps(phys[:-1]))
    with pytest.raises(ValueError, match="physical qubits"):
        hw.prepare_isa(_circuit(), be.target, CircuitParameters(fixed_layout_file=str(bad)), NORB)
    nofrac = GenericBackendV2(num_qubits=2 * NORB, basis_gates=["cz", "rz", "sx", "x"], seed=3)
    with pytest.raises(ValueError, match="rzz"):
        hw.prepare_isa(_circuit(), nofrac.target, CircuitParameters(fixed_layout_file=str(lay), gate_split=True), NORB)


def test_circuit_parameters_defaults_and_validation():
    cp = CircuitParameters()
    assert cp.fixed_layout_file is None and not cp.gate_split and not cp.measure_flip and cp.broken_edge_error == 1.0
    with pytest.raises(ValidationError, match="gate_split needs fixed_layout_file"):
        CircuitParameters(gate_split=True)


def test_dd_skip_reset_qubits_survives_sampler_schema():
    from qiskit import QuantumCircuit

    from sbd.prefect_qiskit_patch import apply_twirling_patch

    import prefect_qiskit.vendors.ibm_quantum.models as models

    assert apply_twirling_patch() is True
    qc = QuantumCircuit(1)
    qc.measure_all()
    dd = {"enable": True, "sequence_type": "XY4", "skip_reset_qubits": True}
    dump = models.SamplerV2Schema.model_validate(
        {"pubs": [[qc, [], 10]], "options": {"dynamical_decoupling": dd}}).options.model_dump(exclude_none=True)
    assert dump["dynamical_decoupling"]["skip_reset_qubits"] is True
    plain = models.SamplerV2Schema.model_validate(
        {"pubs": [[qc, [], 10]], "options": {"dynamical_decoupling": {"enable": True, "sequence_type": "XY4"}}}
    ).options.model_dump(exclude_none=True)
    assert "skip_reset_qubits" not in plain["dynamical_decoupling"]   # unchanged when not requested


def test_dd_skip_reset_qubits_default_on(monkeypatch):
    import sys
    from argparse import Namespace

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    import create_blocks as cb

    none = Namespace(dd_skip_reset_qubits=None)
    assert cb._dd_skip_reset_qubits(none, {}, {}) is True                       # default on
    assert cb._dd_skip_reset_qubits(Namespace(dd_skip_reset_qubits=False), {}, {}) is False
    assert cb._dd_skip_reset_qubits(none, {"dd_skip_reset_qubits": False}, {}) is False
    monkeypatch.setenv("SBD_DD_SKIP_RESET_QUBITS", "0")
    assert cb._dd_skip_reset_qubits(none, {}, cb._env_values()) is False
    monkeypatch.setattr(sys, "argv", ["create_blocks.py", "--no-dd-skip-reset-qubits"])
    assert cb._parse_args().dd_skip_reset_qubits is False
    monkeypatch.setattr(sys, "argv", ["create_blocks.py"])
    assert cb._parse_args().dd_skip_reset_qubits is None
