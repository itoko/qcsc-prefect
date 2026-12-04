"""Opt-in hardware error reduction for the LUCJ sampling circuit (all off by default).

The layout is chosen outside the workflow and passed in as a file (CircuitParameters.fixed_layout_file).

  * Fixed layout: transpile with SetLayout and every VF2PostLayout disabled, so the given placement
    survives; 2q edges with error >= broken_edge_error are dropped from the target first (routing
    through a fixed layout used a broken edge otherwise). The realized layout and the absence of
    gates on broken edges are checked.
  * Gate split (needs the fixed layout and a fractional-gate target): per edge, keep rzz only where
    it beats cz for the gates that edge carries. Same-spin neighbour edges (Givens + same-spin
    Jastrow, two 2q gates either way): rzz only if err(rzz) < err(cz). On-site alpha-beta edges
    (Jastrow only: one rzz or two cz): rzz if err(rzz) < 2 err(cz). Other edges (SWAPs only): no rzz.
  * Measure flip: an X right before each "meas" measurement (after transpile, so it is not
    optimized away) and the bits flipped back after sampling. Occupied qubits are then read as |0>,
    avoiding the larger 1 -> 0 readout error. Applied only when the Hartree-Fock state has more 1s
    than 0s (N_alpha + N_beta > norb); the "test" (reset mitigation) register is never flipped.

Circuit qubits follow ffsim's JW order: alpha orbital c = qubit c, beta orbital c = qubit norb + c.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from qiskit.transpiler import Target

TWO_Q = ("cz", "rzz", "ecr", "cx")


def _copy_target(target: Target, keep) -> Target:
    """A copy of target without the (instruction, qargs) for which keep(name, qargs, props) is False."""
    if target.has_angle_bounds():
        raise ValueError("copying a target with angle bounds is not implemented")
    new = Target(description=target.description, num_qubits=target.num_qubits, dt=target.dt,
                 granularity=target.granularity, min_length=target.min_length,
                 pulse_alignment=target.pulse_alignment, acquire_alignment=target.acquire_alignment,
                 qubit_properties=target.qubit_properties, concurrent_measurements=target.concurrent_measurements)
    for name in target.operation_names:
        op = target.operation_from_name(name)
        props = dict(target[name])
        if inspect.isclass(op) or props == {None: None}:
            # Control-flow instructions (if_else, for_loop, ...) are global and registered as classes:
            # add them without properties (copying them with properties raised a TranspilerError).
            new.add_instruction(op, name=name)
            continue
        props = {q: p for q, p in props.items() if q is not None and keep(name, q, p)}
        new.add_instruction(op, props, name=name)
    return new


def prune_broken_edges(target: Target, max_error: float = 1.0) -> tuple[Target, int]:
    """The target without 2q (instruction, edge) pairs whose error is >= max_error, and how many were dropped."""
    dropped = []

    def keep(name, q, p):
        if name in TWO_Q and len(q) == 2 and p is not None and p.error is not None and p.error >= max_error:
            dropped.append((name, tuple(q)))
            return False
        return True

    return _copy_target(target, keep), len(dropped)


def broken_2q_gates(isa, target: Target, max_error: float = 1.0) -> int:
    """Number of 2q gates of the ISA circuit that sit on edges with error >= max_error in target."""
    n = 0
    for inst in isa.data:
        name = inst.operation.name
        if name in TWO_Q:
            q = tuple(isa.find_bit(x).index for x in inst.qubits)
            p = target[name].get(q) if name in target.operation_names else None
            if p is not None and p.error is not None and p.error >= max_error:
                n += 1
    return n


def split_2q_target(target: Target, physical: list[int], norb: int) -> tuple[Target, dict]:
    """A target in which each edge keeps rzz only where it is the better gate for that edge's role
    (see the module docstring). physical maps circuit qubits (alpha c = c, beta c = norb + c) to
    physical qubits. Returns (new target, counts per role)."""
    if "rzz" not in target.operation_names:
        raise ValueError("gate_split needs a target with rzz (fractional gates)")
    if "cz" not in target.operation_names:
        raise ValueError("gate_split needs a target with cz")
    role = {}
    for c in range(norb):
        role[tuple(sorted((physical[c], physical[norb + c])))] = "onsite"
    for c in range(norb - 1):
        for a, b in ((physical[c], physical[c + 1]), (physical[norb + c], physical[norb + c + 1])):
            role.setdefault(tuple(sorted((a, b))), "line")
    cz = {tuple(sorted(q)): (p.error if p is not None else None) for q, p in target["cz"].items()}
    keep, stats = set(), {"line_rzz": 0, "line_cz": 0, "onsite_rzz": 0, "onsite_cz": 0, "other_removed": 0}
    for q, p in target["rzz"].items():
        e = tuple(sorted(q))
        r_err = p.error if p is not None else None
        c_err = cz.get(e)
        kind = role.get(e, "other")
        if kind == "other" or r_err is None or c_err is None:
            ok = False
        elif kind == "line":
            ok = r_err < c_err
        else:
            ok = r_err < 2 * c_err
        if ok:
            keep.add(tuple(q))
        if kind == "other":
            stats["other_removed"] += 1
        else:
            stats[f"{kind}_{'rzz' if ok else 'cz'}"] += 1
    new = _copy_target(target, lambda name, q, p: name != "rzz" or tuple(q) in keep)
    return new, stats


def _disable_vf2post(pm) -> int:
    """Make every VF2PostLayout in a preset pass manager (nested in routing and in optimization) report
    that no better layout exists. The re-applying ApplyLayout only runs on SOLUTION_FOUND, so the given
    layout is kept. Returns how many passes were replaced."""
    from qiskit.transpiler.passes import VF2PostLayout
    from qiskit.transpiler.passes.layout.vf2_post_layout import VF2PostLayoutStopReason

    count = 0
    seen = set()

    def noop_run(self, dag):
        self.property_set["VF2PostLayout_stop_reason"] = VF2PostLayoutStopReason.NO_BETTER_SOLUTION_FOUND
        return dag

    def walk(obj):
        nonlocal count
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, VF2PostLayout):
            obj.run = noop_run.__get__(obj)
            count += 1
            return
        if isinstance(obj, (list, tuple)):
            for t in obj:
                walk(t)
            return
        for attr in ("_tasks", "tasks"):
            sub = getattr(obj, attr, None)
            if sub is not None and not callable(sub):
                walk(sub)

    for st in pm.stages:
        stage = getattr(pm, st, None)
        if stage is not None:
            walk(stage)
    return count


def transpile_fixed_layout(circuit, target: Target, physical: list[int], optimization_level: int = 3,
                           keep_vf2post: bool = True, broken_edge_error: float = 1.0):
    """Transpile like transpile_custom.transpile_circuit (PRE_INIT, SetLayout, FoldRzzAngle afterwards).
    keep_vf2post=False removes VF2PostLayout so the given layout is kept, and drops broken 2q edges first."""
    from ffsim.qiskit import PRE_INIT
    from qiskit.transpiler import Layout, generate_preset_pass_manager
    from qiskit.transpiler.passes import (
        ApplyLayout,
        BarrierBeforeFinalMeasurements,
        EnlargeWithAncilla,
        FullAncillaAllocation,
        Optimize1qGatesDecomposition,
        RemoveIdentityEquivalent,
        SetLayout,
    )
    from qiskit.transpiler.passmanager import PassManager
    from qiskit_ibm_runtime.transpiler.passes import FoldRzzAngle

    from .transpile_custom import TRANSPILE_SEED

    if not keep_vf2post:
        target, _ = prune_broken_edges(target, broken_edge_error)
    layout = Layout({q: p for q, p in zip(circuit.qubits, physical)})
    pm = generate_preset_pass_manager(optimization_level=optimization_level, seed_transpiler=TRANSPILE_SEED,
                                      target=target)
    pm.pre_init = PRE_INIT
    pm.layout = PassManager([
        BarrierBeforeFinalMeasurements(label="qiskit.transpiler.internal.routing.protection.barrier"),
        SetLayout(layout=layout), FullAncillaAllocation(coupling_map=target.build_coupling_map()),
        EnlargeWithAncilla(), ApplyLayout(),
    ])
    if not keep_vf2post:
        _disable_vf2post(pm)
    if "rzz" in target.operation_names:
        pm.post_optimization = PassManager([FoldRzzAngle(), Optimize1qGatesDecomposition(target=target),
                                            RemoveIdentityEquivalent(target=target)])
    return pm.run(circuit)


def hf_has_more_ones(norb: int, nelec) -> bool:
    """True when the Hartree-Fock bitstring (2 norb bits, N_alpha + N_beta ones) has more 1s than 0s."""
    return int(sum(nelec)) > int(norb)


def add_measure_flip(isa, register: str = "meas"):
    """Insert X right before every measurement into register (on the ISA circuit, so the transpiler cannot
    undo it). The measured bits are inverted; flip_bitarray restores them."""
    out = isa.copy_empty_like()
    creg = next(r for r in isa.cregs if r.name == register)
    cbits = set(creg)
    for inst in isa.data:
        if inst.operation.name == "measure" and inst.clbits[0] in cbits:
            out.x(inst.qubits[0])
        out.append(inst)
    return out


def flip_bitarray(arr):
    """Invert every bit of a BitArray (undoes add_measure_flip)."""
    from qiskit.primitives.containers import BitArray

    return BitArray.from_bool_array(~arr.to_bool_array(order="big"), order="big")


def load_fixed_layout(path: str, num_qubits: int) -> list[int]:
    """Physical qubits for the circuit qubits from a JSON file: a list, or a dict with "physical"."""
    data = json.loads(Path(path).read_text())
    physical = data["physical"] if isinstance(data, dict) else data
    physical = [int(x) for x in physical]
    if len(physical) != num_qubits:
        raise ValueError(f"{path}: {len(physical)} physical qubits for a {num_qubits}-qubit circuit")
    if len(set(physical)) != len(physical):
        raise ValueError(f"{path}: physical qubits are not distinct")
    return physical


def isa_info(isa) -> dict:
    ops = dict(isa.count_ops())
    return {"cz": int(ops.get("cz", 0)), "rzz": int(ops.get("rzz", 0)),
            "depth_2q": int(isa.depth(lambda inst: inst.operation.num_qubits == 2))}


def prepare_isa(vir_circuit, target: Target, circuit_params, norb: int, logger=None):
    """ISA circuit with the fixed layout (and gate split) of circuit_params. Raises if the transpiler moved
    the layout or left a gate on a broken edge. Measure flip is applied separately (apply_measure_flip)."""
    physical = load_fixed_layout(circuit_params.fixed_layout_file, vir_circuit.num_qubits)
    tgt = target
    if circuit_params.gate_split:
        tgt, stats = split_2q_target(target, physical, norb)
        if logger is not None:
            logger.info("[hw] gate split: %s", stats)
    isa = transpile_fixed_layout(vir_circuit, tgt, physical, circuit_params.optimization_level,
                                 keep_vf2post=False, broken_edge_error=circuit_params.broken_edge_error)
    got = [int(x) for x in isa.layout.initial_index_layout(filter_ancillas=True)[: vir_circuit.num_qubits]]
    if got != physical:
        raise RuntimeError("fixed layout was not kept by the transpiler")
    nb = broken_2q_gates(isa, target, circuit_params.broken_edge_error)
    if nb:
        raise RuntimeError(f"the ISA circuit uses {nb} 2q gate(s) on broken edges "
                           f"(error >= {circuit_params.broken_edge_error})")
    if logger is not None:
        logger.info("[hw] fixed layout from %s (VF2PostLayout off, broken edges dropped): %s",
                    circuit_params.fixed_layout_file, isa_info(isa))
    return isa


def apply_measure_flip(isa, circuit_params, norb: int, nelec, logger=None) -> tuple[object, bool]:
    """(ISA circuit, flipped?). Flips only when circuit_params.measure_flip and the HF state has more 1s
    than 0s."""
    if not circuit_params.measure_flip:
        return isa, False
    if not hf_has_more_ones(norb, nelec):
        if logger is not None:
            logger.info("[hw] measure flip requested but not applied: the HF state has %d ones of %d bits "
                        "(not more 1s than 0s)", int(sum(nelec)), 2 * norb)
        return isa, False
    if logger is not None:
        logger.info("[hw] measure flip: X before each meas measurement (HF has %d ones of %d bits)",
                    int(sum(nelec)), 2 * norb)
    return add_measure_flip(isa, "meas"), True
