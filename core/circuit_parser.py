"""Safe Cirq quantum circuit construction, OpenQASM 2.0 parsing, and reference algorithms."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import cirq
import numpy as np

from config.experiment_config import SupportedAlgorithm
from config.settings import get_settings


ALLOWED_GATES_1Q_NO_PARAM = {"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg"}
ALLOWED_GATES_1Q_1PARAM = {"rx", "ry", "rz", "p", "u1"}
ALLOWED_GATES_1Q_2PARAM = {"u2"}
ALLOWED_GATES_1Q_3PARAM = {"u", "u3"}
ALLOWED_GATES_2Q_NO_PARAM = {"cx", "cnot", "cy", "cz", "swap", "iswap"}
ALLOWED_GATES_2Q_1PARAM = {"cp", "crx", "cry", "crz"}
ALLOWED_GATES_3Q_NO_PARAM = {"ccx", "ccz", "cswap"}

ALL_ALLOWED_GATES = (
    ALLOWED_GATES_1Q_NO_PARAM
    | ALLOWED_GATES_1Q_1PARAM
    | ALLOWED_GATES_1Q_2PARAM
    | ALLOWED_GATES_1Q_3PARAM
    | ALLOWED_GATES_2Q_NO_PARAM
    | ALLOWED_GATES_2Q_1PARAM
    | ALLOWED_GATES_3Q_NO_PARAM
)


@dataclass
class CircuitSpec:
    """Bundled Cirq circuit with algorithm metadata and expected output specification."""

    circuit: cirq.Circuit
    algorithm: str
    name: str
    description: str
    expected_outcomes: Set[str] = field(default_factory=set)
    success_predicate_name: Optional[str] = None

    def get_success_predicate(self) -> Optional[Callable[[str], bool]]:
        if self.success_predicate_name == "lsb_zero":
            return lambda bitstring: len(bitstring) > 0 and bitstring[-1] == "0"
        if self.success_predicate_name == "msb_zero":
            return lambda bitstring: len(bitstring) > 0 and bitstring[0] == "0"
        if self.success_predicate_name == "all_zeros":
            return lambda bitstring: len(bitstring) > 0 and set(bitstring) == {"0"}
        if self.success_predicate_name == "ghz":
            return lambda bitstring: len(bitstring) > 0 and (
                set(bitstring) == {"0"} or set(bitstring) == {"1"}
            )
        return None


def sorted_qubits(circuit: cirq.Circuit) -> List[cirq.Qid]:
    """Return sorted qubits in deterministic order."""
    return sorted(circuit.all_qubits())


def strip_measurements(circuit: cirq.Circuit) -> cirq.Circuit:
    """Return a copy of `circuit` containing only unitary/non-measurement operations."""
    ops = [op for op in circuit.all_operations() if not cirq.is_measurement(op)]
    return cirq.Circuit(ops)


def get_measured_qubits(circuit: cirq.Circuit) -> List[cirq.Qid]:
    """Return ordered list of qubits targeted by measurements (or all qubits if none)."""
    measured: List[cirq.Qid] = []
    seen: Set[cirq.Qid] = set()
    for op in circuit.all_operations():
        if cirq.is_measurement(op):
            for q in op.qubits:
                if q not in seen:
                    measured.append(q)
                    seen.add(q)
    return measured if measured else sorted_qubits(circuit)


def validate_circuit(circuit: cirq.Circuit) -> None:
    """Enforce resource limits and safe non-measurement gate bounds."""
    settings = get_settings()
    qubits = sorted_qubits(circuit)
    if len(qubits) < 1 or len(qubits) > settings.max_qubits:
        raise ValueError(
            f"Circuit qubit count ({len(qubits)}) must be between 1 and {settings.max_qubits}."
        )
    non_meas_ops = [op for op in circuit.all_operations() if not cirq.is_measurement(op)]
    if len(non_meas_ops) > settings.max_gates:
        raise ValueError(
            f"Circuit gate count ({len(non_meas_ops)}) exceeds limit of {settings.max_gates}."
        )


def circuit_to_qasm2(circuit: cirq.Circuit) -> str:
    """Serialize a Cirq circuit cleanly to OpenQASM 2.0."""
    return circuit.to_qasm()


def _eval_angle_expr(expr: str) -> float:
    """Safely evaluate basic arithmetic OpenQASM angle expressions (pi, +, -, *, /)."""
    cleaned = expr.strip().lower().replace(" ", "")
    if not re.fullmatch(r"[0-9eE.+\-*/()pi]+", cleaned):
        raise ValueError(f"Unsafe or unsupported angle expression '{expr}'.")
    # Tokenize safe arithmetic without eval()
    cleaned = cleaned.replace("pi", str(math.pi))
    # Simple recursive-descent arithmetic evaluator
    pos = 0

    def parse_expr() -> float:
        val = parse_term()
        while pos < len(cleaned) and cleaned[pos] in "+-":
            op = cleaned[pos]
            _advance()
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> float:
        val = parse_factor()
        while pos < len(cleaned) and cleaned[pos] in "*/":
            op = cleaned[pos]
            _advance()
            rhs = parse_factor()
            if op == "*":
                val *= rhs
            else:
                if rhs == 0.0:
                    raise ValueError("Division by zero in angle expression.")
                val /= rhs
        return val

    def parse_factor() -> float:
        nonlocal pos
        if pos < len(cleaned) and cleaned[pos] in "+-":
            sign = -1.0 if cleaned[pos] == "-" else 1.0
            pos += 1
            return sign * parse_factor()
        if pos < len(cleaned) and cleaned[pos] == "(":
            pos += 1
            val = parse_expr()
            if pos >= len(cleaned) or cleaned[pos] != ")":
                raise ValueError(f"Unmatched '(' in angle expression '{expr}'.")
            pos += 1
            return val
        start = pos
        while pos < len(cleaned) and (cleaned[pos].isdigit() or cleaned[pos] in ".eE"):
            if cleaned[pos] in "eE" and pos + 1 < len(cleaned) and cleaned[pos + 1] in "+-":
                pos += 2
            else:
                pos += 1
        if start == pos:
            raise ValueError(f"Invalid number in angle expression '{expr}'.")
        return float(cleaned[start:pos])

    def _advance() -> None:
        nonlocal pos
        pos += 1

    result = parse_expr()
    if pos != len(cleaned):
        raise ValueError(f"Unexpected trailing characters in angle expression '{expr}'.")
    return float(result)


def _u3_gate(theta: float, phi: float, lam: float) -> cirq.Gate:
    """Create a standard OpenQASM u3(theta, phi, lam) single-qubit unitary gate."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    mat = np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=np.complex128,
    )
    return cirq.MatrixGate(mat, name=f"u3({theta:.3f},{phi:.3f},{lam:.3f})")


def _append_gate(
    circuit: cirq.Circuit,
    qubits: Sequence[cirq.Qid],
    gname: str,
    q_indices: List[int],
    params: List[float],
) -> None:
    g = gname.lower().strip()
    if g not in ALL_ALLOWED_GATES:
        raise ValueError(f"Unsupported or disallowed gate '{g}'.")
    for qi in q_indices:
        if qi < 0 or qi >= len(qubits):
            raise ValueError(f"Qubit index {qi} out of range [0, {len(qubits) - 1}].")
    if len(set(q_indices)) != len(q_indices):
        raise ValueError("Duplicate qubit indices in gate operation.")

    qs = [qubits[i] for i in q_indices]
    if g in ALLOWED_GATES_1Q_NO_PARAM:
        if len(qs) != 1 or params:
            raise ValueError(f"Gate '{g}' requires 1 qubit and 0 parameters.")
        gate_map = {
            "id": cirq.I,
            "x": cirq.X,
            "y": cirq.Y,
            "z": cirq.Z,
            "h": cirq.H,
            "s": cirq.S,
            "sdg": cirq.S**-1,
            "t": cirq.T,
            "tdg": cirq.T**-1,
            "sx": cirq.X**0.5,
            "sxdg": cirq.X**-0.5,
        }
        circuit.append(gate_map[g](qs[0]))
    elif g in ALLOWED_GATES_1Q_1PARAM:
        if len(qs) != 1 or len(params) != 1:
            raise ValueError(f"Gate '{g}' requires 1 qubit and 1 parameter.")
        p0 = params[0]
        if g == "rx":
            circuit.append(cirq.rx(p0)(qs[0]))
        elif g == "ry":
            circuit.append(cirq.ry(p0)(qs[0]))
        elif g == "rz":
            circuit.append(cirq.rz(p0)(qs[0]))
        else:  # p or u1
            circuit.append((cirq.Z ** (p0 / math.pi))(qs[0]))
    elif g in ALLOWED_GATES_1Q_2PARAM:
        if len(qs) != 1 or len(params) != 2:
            raise ValueError(f"Gate '{g}' requires 1 qubit and 2 parameters.")
        circuit.append(_u3_gate(math.pi / 2.0, params[0], params[1])(qs[0]))
    elif g in ALLOWED_GATES_1Q_3PARAM:
        if len(qs) != 1 or len(params) != 3:
            raise ValueError(f"Gate '{g}' requires 1 qubit and 3 parameters.")
        circuit.append(_u3_gate(params[0], params[1], params[2])(qs[0]))
    elif g in ALLOWED_GATES_2Q_NO_PARAM:
        if len(qs) != 2 or params:
            raise ValueError(f"Gate '{g}' requires 2 qubits and 0 parameters.")
        if g in {"cx", "cnot"}:
            circuit.append(cirq.CNOT(qs[0], qs[1]))
        elif g == "cy":
            circuit.append(cirq.ControlledGate(cirq.Y)(qs[0], qs[1]))
        elif g == "cz":
            circuit.append(cirq.CZ(qs[0], qs[1]))
        elif g == "swap":
            circuit.append(cirq.SWAP(qs[0], qs[1]))
        elif g == "iswap":
            circuit.append(cirq.ISWAP(qs[0], qs[1]))
    elif g in ALLOWED_GATES_2Q_1PARAM:
        if len(qs) != 2 or len(params) != 1:
            raise ValueError(f"Gate '{g}' requires 2 qubits and 1 parameter.")
        p0 = params[0]
        if g == "cp":
            circuit.append((cirq.CZ ** (p0 / math.pi))(qs[0], qs[1]))
        elif g == "crx":
            circuit.append(cirq.ControlledGate(cirq.rx(p0))(qs[0], qs[1]))
        elif g == "cry":
            circuit.append(cirq.ControlledGate(cirq.ry(p0))(qs[0], qs[1]))
        elif g == "crz":
            circuit.append(cirq.ControlledGate(cirq.rz(p0))(qs[0], qs[1]))
    elif g in ALLOWED_GATES_3Q_NO_PARAM:
        if len(qs) != 3 or params:
            raise ValueError(f"Gate '{g}' requires 3 qubits and 0 parameters.")
        if g == "ccx":
            circuit.append(cirq.CCX(qs[0], qs[1], qs[2]))
        elif g == "ccz":
            circuit.append(cirq.CCZ(qs[0], qs[1], qs[2]))
        elif g == "cswap":
            circuit.append(cirq.CSWAP(qs[0], qs[1], qs[2]))


def parse_qasm2_safe(qasm_text: str, name: str = "custom_qasm") -> CircuitSpec:
    """Safely parse a subset of OpenQASM 2.0 into a validated Cirq Circuit without eval/exec."""
    if not isinstance(qasm_text, str) or not qasm_text.strip():
        raise ValueError("OpenQASM source cannot be empty.")
    if len(qasm_text) > 50_000:
        raise ValueError("OpenQASM source exceeds maximum length of 50,000 characters.")

    lowered = qasm_text.lower()
    for forbidden in ("import ", "__", "exec(", "eval(", "open(", "os.", "sys."):
        if forbidden in lowered:
            raise ValueError(f"Disallowed token '{forbidden}' in OpenQASM input.")

    qreg_sizes: Dict[str, int] = {}
    qreg_offsets: Dict[str, int] = {}
    total_qubits = 0
    raw_statements = [
        line.split("//", 1)[0].strip()
        for line in qasm_text.splitlines()
    ]
    joined = " ".join(s for s in raw_statements if s)
    stmts = [s.strip() for s in joined.split(";") if s.strip()]

    # First pass: locate qreg declarations
    gate_stmts: List[str] = []
    for stmt in stmts:
        low = stmt.lower()
        if low.startswith("openqasm") or low.startswith("include") or low.startswith("creg"):
            continue
        if low.startswith("qreg "):
            m = re.fullmatch(r"qreg\s+([A-Za-z_]\w*)\[(\d+)\]", stmt)
            if not m:
                raise ValueError(f"Invalid qreg declaration: '{stmt}'")
            rname, rsize = m.group(1), int(m.group(2))
            qreg_offsets[rname] = total_qubits
            qreg_sizes[rname] = rsize
            total_qubits += rsize
        elif low.startswith("barrier"):
            continue
        else:
            gate_stmts.append(stmt)

    if total_qubits <= 0:
        raise ValueError("No qreg declarations found in OpenQASM input.")
    settings = get_settings()
    if total_qubits > settings.max_qubits:
        raise ValueError(f"Total qubits ({total_qubits}) exceeds limit ({settings.max_qubits}).")

    qubits = cirq.LineQubit.range(total_qubits)
    circuit = cirq.Circuit()
    measured_qubits: List[cirq.Qid] = []

    def _resolve_qarg(arg: str) -> int:
        m = re.fullmatch(r"([A-Za-z_]\w*)\[(\d+)\]", arg.strip())
        if not m:
            raise ValueError(f"Invalid qubit argument '{arg}'.")
        rname, idx = m.group(1), int(m.group(2))
        if rname not in qreg_offsets or idx < 0 or idx >= qreg_sizes[rname]:
            raise ValueError(f"Qubit '{arg}' out of bounds.")
        return qreg_offsets[rname] + idx

    for stmt in gate_stmts:
        if stmt.lower().startswith("measure "):
            m = re.fullmatch(r"measure\s+(.+?)\s*->\s*(.+)", stmt, flags=re.IGNORECASE)
            if not m:
                raise ValueError(f"Invalid measure statement: '{stmt}'")
            q_lhs = m.group(1).strip()
            if "[" in q_lhs:
                measured_qubits.append(qubits[_resolve_qarg(q_lhs)])
            elif q_lhs in qreg_offsets:
                for idx in range(qreg_sizes[q_lhs]):
                    measured_qubits.append(qubits[qreg_offsets[q_lhs] + idx])
            else:
                raise ValueError(f"Unknown qubit register in measure: '{q_lhs}'")
            continue

        m = re.fullmatch(r"([A-Za-z_]\w*)(?:\(([^)]*)\))?\s+(.+)", stmt)
        if not m:
            raise ValueError(f"Unrecognized OpenQASM statement: '{stmt}'")
        gname = m.group(1).lower()
        param_str = m.group(2)
        qarg_str = m.group(3)
        params = [_eval_angle_expr(p) for p in param_str.split(",") if p.strip()] if param_str else []
        q_indices = [_resolve_qarg(q) for q in qarg_str.split(",") if q.strip()]
        _append_gate(circuit, qubits, gname, q_indices, params)

    if measured_qubits:
        # Preserve unique ordered measurement qubits
        unique_m = list(dict.fromkeys(measured_qubits))
        circuit.append(cirq.measure(*unique_m, key="m"))
    else:
        circuit.append(cirq.measure(*qubits, key="m"))

    validate_circuit(circuit)
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.CUSTOM.value,
        name=name,
        description="User-supplied OpenQASM 2.0 quantum circuit.",
    )


def build_circuit_from_gate_list(
    num_qubits: int,
    gates: List[Dict],
    name: str = "custom_builder",
    add_measurements: bool = True,
) -> CircuitSpec:
    """Construct and validate a Cirq Circuit from structured JSON gate descriptors."""
    settings = get_settings()
    if num_qubits < 1 or num_qubits > settings.max_qubits:
        raise ValueError(f"num_qubits must be in [1, {settings.max_qubits}].")
    if len(gates) > settings.max_gates:
        raise ValueError(f"Gate list exceeds {settings.max_gates} operations.")

    qubits = cirq.LineQubit.range(num_qubits)
    circuit = cirq.Circuit()
    for entry in gates:
        gname = str(entry.get("gate", "")).lower().strip()
        q_indices = [int(q) for q in entry.get("qubits", [])]
        params = [float(p) for p in entry.get("params", [])]
        _append_gate(circuit, qubits, gname, q_indices, params)

    if add_measurements:
        circuit.append(cirq.measure(*qubits, key="m"))
    validate_circuit(circuit)
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.CUSTOM.value,
        name=name,
        description="Custom circuit built via structured gate sequence.",
    )


def build_bell_state(redundant_pattern: bool = False) -> CircuitSpec:
    """Create a 2-qubit Bell state (|00> + |11>)/sqrt(2)."""
    q = cirq.LineQubit.range(2)
    ops: List[cirq.Operation] = [cirq.H(q[0])]
    if redundant_pattern:
        ops.extend([cirq.X(q[1]), cirq.X(q[1]), cirq.rz(math.pi / 4.0)(q[0]), cirq.rz(-math.pi / 4.0)(q[0])])
    ops.append(cirq.CNOT(q[0], q[1]))
    if redundant_pattern:
        ops.extend([cirq.H(q[1]), cirq.H(q[1])])
    ops.append(cirq.measure(*q, key="m"))
    circuit = cirq.Circuit(ops)
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.BELL_STATE.value,
        name="Bell State (Phi+)" + (" [Unoptimized]" if redundant_pattern else ""),
        description="2-qubit maximally entangled Bell state (|00> + |11>)/sqrt(2).",
        expected_outcomes={"00", "11"},
    )


def build_ghz_state(num_qubits: int = 3, redundant_pattern: bool = False) -> CircuitSpec:
    """Create an n-qubit GHZ state (|0...0> + |1...1>)/sqrt(2)."""
    n = max(2, min(8, int(num_qubits)))
    q = cirq.LineQubit.range(n)
    ops: List[cirq.Operation] = [cirq.H(q[0])]
    for i in range(n - 1):
        ops.append(cirq.CNOT(q[i], q[i + 1]))
        if redundant_pattern and i == 0:
            ops.extend([cirq.Z(q[i + 1]), cirq.Z(q[i + 1])])
    if redundant_pattern:
        ops.extend([cirq.rz(0.35)(q[0]), cirq.rz(-0.35)(q[0])])
    ops.append(cirq.measure(*q, key="m"))
    circuit = cirq.Circuit(ops)
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.GHZ_STATE.value,
        name=f"GHZ State ({n}Q)",
        description=f"{n}-qubit Greenberger-Horne-Zeilinger entangled state.",
        expected_outcomes={"0" * n, "1" * n},
        success_predicate_name="ghz",
    )


def build_quantum_teleportation(redundant_pattern: bool = False) -> CircuitSpec:
    """Coherent deferred-measurement quantum teleportation verification circuit (3 qubits).

    Teleports |+> on q0 to q2 and uncomputes H(q2). Ideally q2 (index 2 in bitstring q0 q1 q2)
    is measured as 0 with probability 1.0, exposing both bit-flip and phase-flip channel faults.
    """
    q = cirq.LineQubit.range(3)
    ops: List[cirq.Operation] = [
        cirq.H(q[0]),
        cirq.H(q[1]),
        cirq.CNOT(q[1], q[2]),
    ]
    if redundant_pattern:
        ops.extend([cirq.X(q[2]), cirq.X(q[2])])
    ops.extend([
        cirq.CNOT(q[0], q[1]),
        cirq.H(q[0]),
        cirq.CNOT(q[1], q[2]),
        cirq.CZ(q[0], q[2]),
        cirq.H(q[2]),
        cirq.measure(*q, key="m"),
    ])
    circuit = cirq.Circuit(ops)
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.TELEPORTATION.value,
        name="Quantum Teleportation (3Q)",
        description=(
            "Coherent quantum teleportation of |+> from q0 to q2 with uncomputation check "
            "(valid outcomes have q2 = 0)."
        ),
        expected_outcomes={"000", "010", "100", "110"},
        success_predicate_name="lsb_zero",
    )


def build_deutsch_jozsa(
    num_qubits: int = 3, balanced: bool = True, redundant_pattern: bool = False
) -> CircuitSpec:
    """Create an n-qubit Deutsch-Jozsa circuit (n-1 input qubits + 1 ancilla)."""
    n = max(2, min(8, int(num_qubits)))
    input_n = n - 1
    q = cirq.LineQubit.range(n)
    ops: List[cirq.Operation] = [cirq.X(q[n - 1]), cirq.H(q[n - 1])]
    for i in range(input_n):
        ops.append(cirq.H(q[i]))
    if balanced:
        for i in range(input_n):
            ops.append(cirq.CNOT(q[i], q[n - 1]))
            if redundant_pattern and i == 0:
                ops.extend([cirq.H(q[i]), cirq.H(q[i])])
    elif redundant_pattern:
        ops.extend([cirq.X(q[n - 1]), cirq.X(q[n - 1])])
    for i in range(input_n):
        ops.append(cirq.H(q[i]))
    ops.append(cirq.measure(*q[:input_n], key="m"))
    circuit = cirq.Circuit(ops)

    expected = {"1" * input_n} if balanced else {"0" * input_n}
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.DEUTSCH_JOZSA.value,
        name=f"Deutsch-Jozsa ({'Balanced' if balanced else 'Constant'}, {n}Q)",
        description=(
            f"{n}-qubit Deutsch-Jozsa algorithm ({input_n} input + 1 ancilla) with "
            f"{'linear XOR balanced' if balanced else 'constant zero'} oracle."
        ),
        expected_outcomes=expected,
    )


def _mcz_ops(qubits: Sequence[cirq.Qid]) -> List[cirq.Operation]:
    """Decompose a multi-controlled Z gate cleanly into <= 2-qubit operations for realistic noise."""
    if len(qubits) == 2:
        return [cirq.CZ(qubits[0], qubits[1])]
    if len(qubits) == 3:
        raw = [cirq.H(qubits[2]), cirq.CCX(qubits[0], qubits[1], qubits[2]), cirq.H(qubits[2])]
        decomposed = cirq.decompose(raw, keep=lambda op: len(op.qubits) <= 2)
        return list(decomposed)
    # 4 qubits via MultiControl Z decomposition
    ctrl_z = cirq.Z.controlled(len(qubits) - 1)
    decomposed = cirq.decompose(ctrl_z(*qubits), keep=lambda op: len(op.qubits) <= 2)
    return list(decomposed)


def build_grover_search(
    num_qubits: int = 3,
    marked_state: Optional[str] = None,
    redundant_pattern: bool = False,
) -> CircuitSpec:
    """Create Grover's amplitude amplification search circuit for 2, 3, or 4 qubits."""
    n = max(2, min(4, int(num_qubits)))
    if marked_state is None:
        marked_state = {2: "11", 3: "101", 4: "1010"}[n]
    if len(marked_state) != n or any(c not in {"0", "1"} for c in marked_state):
        raise ValueError(f"marked_state must be a {n}-bit binary string.")

    iterations = {2: 1, 3: 2, 4: 3}[n]
    q = cirq.LineQubit.range(n)
    ops: List[cirq.Operation] = [cirq.H(q[i]) for i in range(n)]
    zero_bits = [i for i in range(n) if marked_state[i] == "0"]

    for it in range(iterations):
        for qb in zero_bits:
            ops.append(cirq.X(q[qb]))
        ops.extend(_mcz_ops(q))
        for qb in zero_bits:
            ops.append(cirq.X(q[qb]))

        if redundant_pattern and it == 0:
            ops.extend([cirq.Z(q[0]), cirq.Z(q[0])])

        for i in range(n):
            ops.extend([cirq.H(q[i]), cirq.X(q[i])])
        ops.extend(_mcz_ops(q))
        for i in range(n):
            ops.extend([cirq.X(q[i]), cirq.H(q[i])])

    ops.append(cirq.measure(*q, key="m"))
    circuit = cirq.Circuit(ops)
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.GROVER_SEARCH.value,
        name=f"Grover's Search ({n}Q, target=|{marked_state}>)",
        description=f"{n}-qubit Grover search ({iterations} iteration(s)) amplifying |{marked_state}>.",
        expected_outcomes={marked_state},
    )


def build_qft(num_qubits: int = 3, redundant_pattern: bool = False) -> CircuitSpec:
    """Create an n-qubit Quantum Fourier Transform circuit acting on |+>^n -> |0...0>."""
    n = max(2, min(6, int(num_qubits)))
    q = cirq.LineQubit.range(n)
    ops: List[cirq.Operation] = [cirq.H(q[i]) for i in range(n)]

    for j in range(n - 1, -1, -1):
        ops.append(cirq.H(q[j]))
        for k in range(j - 1, -1, -1):
            exponent = 1.0 / (2 ** (j - k))
            ops.append((cirq.CZ**exponent)(q[k], q[j]))
        if redundant_pattern and j == n - 1:
            ops.extend([cirq.rz(0.25)(q[j]), cirq.rz(-0.25)(q[j])])

    for i in range(n // 2):
        ops.append(cirq.SWAP(q[i], q[n - 1 - i]))

    ops.append(cirq.measure(*q, key="m"))
    circuit = cirq.Circuit(ops)
    return CircuitSpec(
        circuit=circuit,
        algorithm=SupportedAlgorithm.QFT.value,
        name=f"Quantum Fourier Transform ({n}Q)",
        description=f"{n}-qubit QFT applied to |+>^{n} yielding |{'0'*n}> ideally.",
        expected_outcomes={"0" * n},
        success_predicate_name="all_zeros",
    )


def build_qec_repetition_code(redundant_pattern: bool = False) -> CircuitSpec:
    """5-qubit (3 data + 2 syndrome ancilla) bit-flip QEC syndrome extraction circuit.

    Encodes logical |1_L> = |111> on data qubits (q0,q1,q2), extracts parity checks Z0Z1 and Z1Z2
    onto syndrome ancillas (q3,q4), and measures all 5 qubits (valid noiseless outcome: '11100').
    """
    q = cirq.LineQubit.range(5)
    ops: List[cirq.Operation] = [
        cirq.X(q[0]),
        cirq.CNOT(q[0], q[1]),
        cirq.CNOT(q[0], q[2]),
    ]
    if redundant_pattern:
        ops.extend([cirq.Z(q[1]), cirq.Z(q[1]), cirq.H(q[2]), cirq.H(q[2])])
    ops.extend([
        cirq.CNOT(q[0], q[3]),
        cirq.CNOT(q[1], q[3]),
        cirq.CNOT(q[1], q[4]),
        cirq.CNOT(q[2], q[4]),
        cirq.measure(*q, key="m"),
    ])
    return CircuitSpec(
        circuit=cirq.Circuit(ops),
        algorithm=SupportedAlgorithm.QEC_REPETITION.value,
        name="QEC 3-Qubit Bit-Flip Syndrome Code (5Q)",
        description="Logical |111> encoding with Z0Z1 & Z1Z2 parity syndrome checks on ancillas q3, q4.",
        expected_outcomes={"11100"},
    )


def build_qaoa_maxcut(redundant_pattern: bool = False) -> CircuitSpec:
    """3-qubit depth-1 QAOA MaxCut circuit on a 3-node triangle graph (optimal cuts exclude 000, 111)."""
    q = cirq.LineQubit.range(3)
    gamma = -11.0 * math.pi / 12.0
    beta = -math.pi / 12.0
    ops: List[cirq.Operation] = [cirq.H(q[i]) for i in range(3)]
    for u, v in [(0, 1), (1, 2), (0, 2)]:
        ops.append(cirq.CNOT(q[u], q[v]))
        ops.append(cirq.rz(2.0 * gamma)(q[v]))
        ops.append(cirq.CNOT(q[u], q[v]))
    if redundant_pattern:
        ops.extend([cirq.X(q[0]), cirq.X(q[0])])
    for i in range(3):
        ops.append(cirq.rx(2.0 * beta)(q[i]))
    ops.append(cirq.measure(*q, key="m"))
    return CircuitSpec(
        circuit=cirq.Circuit(ops),
        algorithm=SupportedAlgorithm.QAOA_MAXCUT.value,
        name="QAOA MaxCut (3Q Triangle, p=1)",
        description="3-qubit QAOA p=1 for MaxCut on K3 (valid cut states exclude '000' and '111').",
        expected_outcomes={"001", "010", "011", "100", "101", "110"},
    )


def build_bernstein_vazirani(
    secret: str = "101", redundant_pattern: bool = False
) -> CircuitSpec:
    """Create a Bernstein-Vazirani circuit recovering hidden binary string `secret` in 1 query."""
    if not secret or any(c not in {"0", "1"} for c in secret):
        raise ValueError("secret must be a non-empty binary string.")
    n = len(secret)
    q = cirq.LineQubit.range(n + 1)
    ops: List[cirq.Operation] = [cirq.X(q[n]), cirq.H(q[n])]
    for i in range(n):
        ops.append(cirq.H(q[i]))
    for i, ch in enumerate(secret):
        if ch == "1":
            ops.append(cirq.CNOT(q[i], q[n]))
    if redundant_pattern:
        ops.extend([cirq.Z(q[0]), cirq.Z(q[0])])
    for i in range(n):
        ops.append(cirq.H(q[i]))
    ops.append(cirq.measure(*q[:n], key="m"))
    return CircuitSpec(
        circuit=cirq.Circuit(ops),
        algorithm=SupportedAlgorithm.BERNSTEIN_VAZIRANI.value,
        name=f"Bernstein-Vazirani (s='{secret}')",
        description=f"Single-query phase-kickback recovery of hidden {n}-bit string '{secret}'.",
        expected_outcomes={secret},
    )


def build_superdense_coding(
    message: str = "11", redundant_pattern: bool = False
) -> CircuitSpec:
    """Create a 2-qubit Superdense Coding circuit transmitting 2 classical bits via 1 physical qubit."""
    if message not in {"00", "01", "10", "11"}:
        raise ValueError("message must be one of '00', '01', '10', '11'.")
    q = cirq.LineQubit.range(2)
    ops: List[cirq.Operation] = [cirq.H(q[0]), cirq.CNOT(q[0], q[1])]
    if message[1] == "1":
        ops.append(cirq.X(q[0]))
    if message[0] == "1":
        ops.append(cirq.Z(q[0]))
    if redundant_pattern:
        ops.extend([cirq.H(q[1]), cirq.H(q[1])])
    ops.extend([cirq.CNOT(q[0], q[1]), cirq.H(q[0]), cirq.measure(*q, key="m")])
    return CircuitSpec(
        circuit=cirq.Circuit(ops),
        algorithm=SupportedAlgorithm.SUPERDENSE_CODING.value,
        name=f"Superdense Coding (msg='{message}')",
        description=f"Encodes 2 classical bits '{message}' on q0 of a shared Bell pair and decodes at Bob.",
        expected_outcomes={message},
    )


def build_quantum_half_adder(
    a: int = 1, b: int = 1, redundant_pattern: bool = False
) -> CircuitSpec:
    """4-qubit reversible quantum half-adder: inputs (q0=A, q1=B), outputs (q2=Sum, q3=Carry)."""
    q = cirq.LineQubit.range(4)
    ops: List[cirq.Operation] = []
    if a == 1:
        ops.append(cirq.X(q[0]))
    if b == 1:
        ops.append(cirq.X(q[1]))
    if redundant_pattern:
        ops.extend([cirq.X(q[2]), cirq.X(q[2])])
    # Carry = A AND B via Toffoli (decomposed to <=2Q gates for realistic noise)
    ops.extend(cirq.decompose(cirq.CCX(q[0], q[1], q[3]), keep=lambda op: len(op.qubits) <= 2))
    # Sum = A XOR B
    ops.extend([cirq.CNOT(q[0], q[2]), cirq.CNOT(q[1], q[2]), cirq.measure(q[2], q[3], key="m")])
    sum_bit = a ^ b
    carry_bit = a & b
    expected = f"{sum_bit}{carry_bit}"
    return CircuitSpec(
        circuit=cirq.Circuit(ops),
        algorithm=SupportedAlgorithm.HALF_ADDER.value,
        name=f"Quantum Half-Adder ({a}+{b} -> Sum={sum_bit}, Carry={carry_bit})",
        description=f"Reversible binary half-adder computing {a} + {b} = {expected} (Sum, Carry).",
        expected_outcomes={expected},
    )


def build_grover_sudoku(
    iterations: int = 2, redundant_pattern: bool = False
) -> CircuitSpec:
    """4-qubit Grover SAT solver for 2x2 Binary Mini-Sudoku (valid checkerboards: '0110', '1001')."""
    q = cirq.LineQubit.range(4)
    ops: List[cirq.Operation] = [cirq.H(q[i]) for i in range(4)]

    for it in range(max(1, min(5, int(iterations)))):
        # Oracle flips phase of |0110> and |1001>
        ops.extend([cirq.X(q[0]), cirq.X(q[3])])
        ops.extend(_mcz_ops(q))
        ops.extend([cirq.X(q[0]), cirq.X(q[3])])

        ops.extend([cirq.X(q[1]), cirq.X(q[2])])
        ops.extend(_mcz_ops(q))
        ops.extend([cirq.X(q[1]), cirq.X(q[2])])

        if redundant_pattern and it == 0:
            ops.extend([cirq.Z(q[0]), cirq.Z(q[0])])

        # 4-qubit Diffuser
        for i in range(4):
            ops.extend([cirq.H(q[i]), cirq.X(q[i])])
        ops.extend(_mcz_ops(q))
        for i in range(4):
            ops.extend([cirq.X(q[i]), cirq.H(q[i])])

    ops.append(cirq.measure(*q, key="m"))
    return CircuitSpec(
        circuit=cirq.Circuit(ops),
        algorithm=SupportedAlgorithm.GROVER_SUDOKU.value,
        name=f"Grover 2x2 Sudoku SAT Solver (k={iterations})",
        description="4-qubit SAT amplitude amplification locating valid 2x2 Sudoku boards {'0110', '1001'}.",
        expected_outcomes={"0110", "1001"},
    )


def build_example_circuit(
    algorithm: SupportedAlgorithm | str,
    num_qubits: int = 3,
    redundant_pattern: bool = False,
) -> CircuitSpec:
    """Factory returning any supported example circuit."""
    alg = SupportedAlgorithm(algorithm) if isinstance(algorithm, str) else algorithm
    if alg == SupportedAlgorithm.BELL_STATE:
        return build_bell_state(redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.GHZ_STATE:
        return build_ghz_state(num_qubits=num_qubits, redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.TELEPORTATION:
        return build_quantum_teleportation(redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.DEUTSCH_JOZSA:
        return build_deutsch_jozsa(num_qubits=num_qubits, redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.GROVER_SEARCH:
        return build_grover_search(num_qubits=num_qubits, redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.QFT:
        return build_qft(num_qubits=num_qubits, redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.QEC_REPETITION:
        return build_qec_repetition_code(redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.QAOA_MAXCUT:
        return build_qaoa_maxcut(redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.BERNSTEIN_VAZIRANI:
        secret = "10110"[: max(2, min(5, int(num_qubits)))]
        return build_bernstein_vazirani(secret=secret, redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.SUPERDENSE_CODING:
        return build_superdense_coding(message="11", redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.HALF_ADDER:
        return build_quantum_half_adder(a=1, b=1, redundant_pattern=redundant_pattern)
    if alg == SupportedAlgorithm.GROVER_SUDOKU:
        return build_grover_sudoku(iterations=2, redundant_pattern=redundant_pattern)
    raise ValueError(f"Unsupported preset algorithm: {algorithm}")
