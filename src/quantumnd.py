"""
quantumnd.py -- single-file Python front end for QuantumND_imag / QuantumND_real (prototype, typed version).

Units: carriers by wavelength (nm) or frequency (a.u.), strengths by intensity (W/cm^2) or amplitude (a.u.), for the
classical (ClassicalMode: intensity|amplitude, wavelength|frequency) and the quantized modes (QuantumMode: f0|intensity_per_photon,
frequency|wavelength), with the conversion constants of parameters.c.

One run file defines everything (imaginary time, real time, optional quantum light) with typed classes:
    run = Run(system=System(...), imag=Imag(...), real=Real(...), light=Light(...))
so that editors (VS Code, PyCharm, Jupyter) complete the parameter names, show types, defaults and allowed values,
and flag typos. This module also
  * lists every parameter with its default and allowed values:     python3 quantumnd.py   (or help(Real), Real? in Jupyter)
  * writes a fully commented run file to start from:               python3 quantumnd.py --template [imag|real] > my_run.py
  * checks everything at once (types, ranges, choices, imag/real consistency, existing output.imag)
  * writes params.imag (run.write_imag(), once) and params.real (run.write_real(), as many as needed), plus the
    quantum-light file; a real-time run file only needs Real and Light: the system is read from output.imag.
The C code is unchanged and still validates the files it reads.
Requires Python >= 3.8 (dataclasses, typing.Literal, typing.get_origin) and numpy.
"""
import sys
if sys.version_info < (3, 8):
    sys.exit("quantumnd.py needs Python >= 3.8 (this is Python %s): load a newer Python (e.g. module load python, or conda)" % sys.version.split()[0])
import dataclasses
import math
import os
import typing
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Union

Potential = Literal["H_1D", "H_2D", "H_3D", "Ne_2D", "Ne_short_2D", "Ar_2D", "Kr_2D", "Xe_2D"]
IntegratorName = Literal["Verlet", "BM4", "BM6", "RKN4"]
Envelope = Literal["constant", "trapz", "cos2", "cos4"]
Observable = Literal["norm", "energy", "dipole_r", "dipole_v", "Lz", "photon_number", "PED", "PMD", "wavefunction"]

pos = lambda x: x > 0
nonneg = lambda x: x >= 0
pow2 = lambda n: n > 0 and (n & (n - 1)) == 0

AU_FREQUENCY_NM = 45.5637639947958   # angular frequency (a.u.) times wavelength (nm), as in parameters.c
AU_FIELD = 5.33803e-9                # electric field (a.u.) per sqrt(intensity in W/cm^2), as in parameters.c


def P(default=dataclasses.MISSING, *, key="-", kind="float", size="1", allowed="any", doc="", check=None):
    """Field of a parameter: default value and metadata (key in the params file, type, size, allowed values, documentation)."""
    meta = dict(key=key, kind=kind, size=size, allowed=allowed, doc=doc, check=check)
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda d=default: list(d) if isinstance(d, list) else dict(d), metadata=meta)
    return field(default=default, metadata=meta)


# ------------------------------------------------------------------------------------------------------------------
# Parameters (one class per section)
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class System:
    """System, shared by both stages."""
    dimension: Literal[1, 2, 3] = P(key="DIMENSION", kind="int", allowed="1, 2, 3", doc="dimension of the configuration space")
    potential: Potential = P("H_3D", key="POTENTIAL", kind="str", allowed="see type", doc="model potential")
    dr: Union[float, List[float]] = P(0.1, key="DR", size="dim", allowed="> 0 (one per dimension)", doc="grid step (a.u.)", check=pos)


@dataclass
class Imag:
    """Imaginary-time propagation (params.imag)."""
    output: str = P("output.imag", key="OUTPUT_IMAG", kind="str", allowed="file name", doc="output of the imaginary-time run (input of the real-time run)")
    nr: Union[int, List[int]] = P(256, key="NR", kind="int", size="dim", allowed="power of 2 (one per dimension)", doc="grid points", check=pow2)
    n_states: int = P(1, key="N_STATES", kind="int", allowed=">= 1", doc="number of eigenstates to compute", check=pos)
    integrator: IntegratorName = P("BM4", key="INTEGRATOR", kind="str", allowed="see type", doc="split-operator integrator")
    dt: float = P(0.1, key="DT", allowed="> 0", doc="time step (a.u.)", check=pos)
    t_integration: float = P(100.0, key="TINTEGRATION", allowed="> 0", doc="imaginary-time duration (a.u.)", check=pos)


@dataclass
class ClassicalMode:
    """One classical mode of the field (c-number pulse)."""
    intensity: Optional[float] = P(None, key="INTENSITY", allowed=">= 0 (W/cm^2), or give amplitude", doc="peak intensity (1e14 if neither is given)", check=nonneg)
    amplitude: Optional[float] = P(None, allowed=">= 0 (a.u.), or give intensity", doc="peak electric-field amplitude", check=nonneg)
    wavelength: Optional[float] = P(None, key="LAMBDA", allowed="> 0 (nm), or give frequency", doc="wavelength (800 if neither is given)", check=pos)
    frequency: Optional[float] = P(None, key="FREQUENCY", allowed="> 0 (a.u.), or give wavelength", doc="angular frequency", check=pos)
    ellipticity: float = P(0.0, key="ELLIPTICITY", allowed="any", doc="ellipticity (2D and more)")
    cep: float = P(0.0, key="CEP", allowed="any (rad)", doc="carrier-envelope phase")
    envelope: Envelope = P("cos4", key="ENVELOPE", kind="str", allowed="see type", doc="envelope")
    duration: float = P(220.638, key="DURATION", allowed="> 0 (a.u.)", doc="duration", check=pos)
    delay: float = P(0.0, key="DELAY", allowed=">= 0 (a.u.)", doc="delay", check=nonneg)


@dataclass
class Real:
    """Real-time propagation (params.real)."""
    nr: Union[int, List[int]] = P(256, key="NR", kind="int", size="dim", allowed="power of 2, >= imaginary-time NR", doc="grid points", check=pow2)
    states: List[int] = P([1], key="J_STATES", kind="int", size="list", allowed="indices in 1..n_states (imag)", doc="eigenstates superposed in the initial state", check=pos)
    coeffs: List[complex] = P([1.0], key="COEFFS_STATES", kind="complex", size="list", allowed="one complex per state", doc="coefficients of the superposition (normalized by the code)")
    cap: List[float] = P([0.0, 0.0], key="CAP", size="2", allowed="strength >= 0, width >= 0", doc="complex absorbing potential", check=nonneg)
    gauge: Literal["length", "velocity"] = P("length", key="GAUGE", kind="str", allowed="see type (quantum light: velocity recommended, real polarizations)", doc="gauge")
    integrator: IntegratorName = P("BM4", key="INTEGRATOR", kind="str", allowed="see type", doc="split-operator integrator")
    dt: float = P(0.1, key="DT", allowed="> 0", doc="time step (a.u.)", check=pos)
    t_integration: float = P(220.638, key="TINTEGRATION", allowed=">= dt", doc="duration (a.u.)", check=pos)
    classical: List[ClassicalMode] = P([], kind="mode", size="list", allowed="list of ClassicalMode", doc="classical modes")
    dt_save: float = P(1.0, key="DT_SAVE", allowed="> 0", doc="interval of the time-dependent observables (a.u.)", check=pos)
    observables: List[Observable] = P([], key="OBSERVABLES", kind="str", size="list", allowed="see type", doc="observables to compute")
    p_max: Union[float, List[float]] = P(1.0, key="P_MAX", size="dim", allowed="> 0 (one per dimension)", doc="momentum range of the PMD/PED (a.u.)", check=pos)
    r_mask: List[float] = P([20.0, 30.0], key="R_MASK", size="2", allowed="0 <= R_min < R_max", doc="mask removing the bound part before PMD/PED", check=nonneg)
    de: float = P(0.01, key="DE", allowed="> 0", doc="energy step (and smoothing) of the PED (a.u.)", check=pos)
    ne: int = P(100, key="NE", kind="int", allowed=">= 1", doc="number of energies of the PED", check=pos)


@dataclass
class QuantumMode:
    """One quantized mode of light (truncated Fock basis)."""
    fock_dim: int = P(kind="int", allowed="1..256", doc="Fock dimension (photon numbers 0..fock_dim-1)", check=lambda d: 1 <= d <= 256)
    polarization: List[complex] = P(kind="complex", size="dim", allowed="one complex per dimension", doc="polarization vector, e.g. [1.] in 1D, [1, 1j] circular (normalized)")
    frequency: Optional[float] = P(None, allowed="> 0 (a.u.), or give wavelength", doc="angular frequency (frequency or wavelength is required)", check=pos)
    wavelength: Optional[float] = P(None, allowed="> 0 (nm), or give frequency", doc="wavelength", check=pos)
    f0: Optional[float] = P(None, allowed="any (a.u.), or give intensity_per_photon", doc="vacuum field amplitude (f0 or intensity_per_photon is required)")
    intensity_per_photon: Optional[float] = P(None, allowed=">= 0 (W/cm^2), or give f0", doc="intensity of a coherent state with <n>=1 photon, F0=2 f0", check=nonneg)
    envelope: Envelope = P("cos4", kind="str", allowed="see type", doc="envelope")
    duration: float = P(100.0, allowed="> 0 (a.u.)", doc="duration", check=pos)
    delay: float = P(0.0, allowed=">= 0 (a.u.)", doc="delay", check=nonneg)
    phase: float = P(0.0, allowed="any (rad)", doc="carrier phase")


@dataclass
class Light:
    """Quantized modes and their initial state (written to the quantum-light file)."""
    modes: List[QuantumMode] = P(kind="mode", size="list", allowed="list of QuantumMode", doc="quantized modes")
    state: object = P(kind="state", allowed="vector of size prod(fock_dim)", doc="initial state (fock_state, coherent_state, product_state)")
    file: str = P("initial_state.bin", kind="str", allowed="file name", doc="quantum-light file")


SECTIONS = (System, Imag, Real, ClassicalMode, QuantumMode, Light)


# ------------------------------------------------------------------------------------------------------------------
# Documentation: help(), show() and template, all generated from the classes
# ------------------------------------------------------------------------------------------------------------------
def _choices(cls, name):
    """Allowed values of a Literal parameter (also inside List[...] or Union[...]), else None."""
    def find(tp):
        if typing.get_origin(tp) is Literal:
            return typing.get_args(tp)
        for arg in typing.get_args(tp):
            found = find(arg)
            if found:
                return found
        return None
    return find(typing.get_type_hints(cls)[name])


def _allowed(cls, f):
    choices = _choices(cls, f.name)
    return " | ".join(map(str, choices)) if choices else f.metadata["allowed"]


def _default(f):
    if f.default is not dataclasses.MISSING:
        return repr(f.default)
    if f.default_factory is not dataclasses.MISSING:
        return repr(f.default_factory())
    return "REQUIRED"


for _cls in SECTIONS:  # Docstrings listing every parameter: shown by help(Real), Real? (Jupyter) and editors on hover
    _cls.__doc__ = _cls.__doc__ + "\n\nParameters:\n" + "\n".join(
        f"    {f.name} = {_default(f)}  [{_allowed(_cls, f)}]  {f.metadata['doc']}" for f in dataclasses.fields(_cls))


def show():
    """Print every parameter with its default and allowed values."""
    for cls in SECTIONS:
        print(f"\n{cls.__name__}(...)  -- {cls.__doc__.splitlines()[0]}")
        for f in dataclasses.fields(cls):
            print(f"  {f.name:20s} {f.metadata['key']:13s} default {_default(f):18s} allowed: {_allowed(cls, f):55s} {f.metadata['doc']}")


def template(stage="all"):
    """A run file (stage: all, imag or real) with every parameter at its default value and the allowed values in comments."""
    def block(cls, indent, skip=()):
        lines = []
        for f in dataclasses.fields(cls):
            if f.name in skip:
                continue
            value = "None" if _default(f) == "REQUIRED" else _default(f)
            req = "REQUIRED: " if _default(f) == "REQUIRED" else ""
            lines.append(f"{indent}{f.name}={value},{' ' * max(1, 30 - len(f.name) - len(value))}# {req}{_allowed(cls, f)} -- {f.metadata['doc']}")
        return "\n".join(lines)
    imag_part = f"""    system=System(
{block(System, " " * 8)}
    ),
    imag=Imag(
{block(Imag, " " * 8)}
    ),
"""
    real_part = f"""    real=Real(
{block(Real, " " * 8, skip=("classical",))}
        classical=[  # one ClassicalMode per classical mode (empty: none)
            # ClassicalMode({", ".join(f"{f.name}={_default(f)}" for f in dataclasses.fields(ClassicalMode))}),
        ],
    ),
    light=None,  # or Light(modes=[QuantumMode(fock_dim=..., frequency=..., f0=..., polarization=[...]), ...], state=psi)
"""
    header = "from quantumnd import Run, System, Imag, Real, ClassicalMode, QuantumMode, Light\nfrom generate_quantum_light import fock_state, coherent_state, product_state\n\n"
    if stage == "imag":
        return header + "run = Run(\n" + imag_part + ")\nrun.write_imag()  # params.imag: run QuantumND_imag once\n"
    if stage == "real":
        return header + "run = Run(\n" + real_part + '    imag_output="output.imag",  # existing output of the imaginary-time stage (system read from its header)\n' + ")\nrun.write_real()  # params.real (and the quantum-light file)\n"
    return header + "run = Run(\n" + imag_part + real_part + ")\nrun.write()  # params.imag and params.real\n"


# ------------------------------------------------------------------------------------------------------------------
# Checks
# ------------------------------------------------------------------------------------------------------------------
def _check_object(label, obj, cls, dim, errors):
    """Check one section against its class: required values, sizes, types, choices, ranges. Returns the normalized values."""
    if not isinstance(obj, cls):
        errors.append(f"{label}: expected {cls.__name__}(...), got {type(obj).__name__}")
        return {}
    values = {}
    for f in dataclasses.fields(cls):
        m, v = f.metadata, getattr(obj, f.name)
        if v is None and _default(f) == "REQUIRED":
            errors.append(f"{label}: '{f.name}' is required ({_allowed(cls, f)})")
            continue
        if v is None:  # Optional parameter not given (alternative of another one)
            values[f.name] = None
            continue
        if m["kind"] in ("mode", "state"):
            values[f.name] = v
            continue
        seq = list(v) if isinstance(v, (list, tuple)) else ([v] * dim if m["size"] == "dim" else [v])
        expected = {"1": 1, "2": 2, "dim": dim}.get(m["size"])
        if expected is not None and len(seq) != expected:
            errors.append(f"{label}: '{f.name}' needs {expected} value(s), got {len(seq)}")
        choices = _choices(cls, f.name)
        for x in seq:
            ok_type = {"int": isinstance(x, int) and not isinstance(x, bool), "float": isinstance(x, (int, float)) and not isinstance(x, bool),
                       "complex": isinstance(x, (int, float, complex)), "str": isinstance(x, str)}[m["kind"]]
            if not ok_type:
                errors.append(f"{label}: '{f.name}' = {x!r} is not of type {m['kind']}")
            elif choices and x not in choices:
                errors.append(f"{label}: '{f.name}' = {x!r} is not one of: {', '.join(map(str, choices))}")
            elif m["check"] and not m["check"](x):
                errors.append(f"{label}: '{f.name}' = {x!r} is not allowed ({m['allowed']})")
        values[f.name] = seq if m["size"] != "1" else seq[0]
    return values


def _one_of(values, label, a, b, errors, required=True):
    """Name of the parameter given among a and b (exactly one if required, at most one otherwise)."""
    given = [k for k in (a, b) if values.get(k) is not None]
    if len(given) == 2:
        errors.append(f"{label}: give either '{a}' or '{b}', not both")
        return "both"
    if not given:
        if required:
            errors.append(f"{label}: '{a}' or '{b}' is required")
        return None
    return given[0]


def _resolve_classical(v, label, errors):
    """Carrier (wavelength in nm and frequency in a.u.) and intensity (W/cm^2) of a classical mode from the given alternatives."""
    try:
        carrier = _one_of(v, label, "wavelength", "frequency", errors, required=False)
        if carrier == "frequency":
            v["wavelength"] = AU_FREQUENCY_NM/v["frequency"]
        elif carrier != "both":
            v["wavelength"] = v["wavelength"] if carrier else 800.0
            v["frequency"] = AU_FREQUENCY_NM/v["wavelength"]
        v["by_frequency"] = (carrier == "frequency")
        strength = _one_of(v, label, "intensity", "amplitude", errors, required=False)
        if strength == "amplitude":
            v["intensity"] = (v["amplitude"]/AU_FIELD)**2
        elif strength is None:
            v["intensity"] = 1e14
    except (ZeroDivisionError, TypeError):
        pass  # Invalid values, already reported


def _resolve_quantum(v, label, errors):
    """Frequency (a.u.) and vacuum amplitude f0 (a.u.) of a quantized mode from the given alternatives."""
    try:
        if _one_of(v, label, "frequency", "wavelength", errors) == "wavelength":
            v["frequency"] = AU_FREQUENCY_NM/v["wavelength"]
        if _one_of(v, label, "f0", "intensity_per_photon", errors) == "intensity_per_photon":
            v["f0"] = AU_FIELD*math.sqrt(v["intensity_per_photon"])/2  # Coherent state with <n>=1: F0=2 f0
    except (ZeroDivisionError, TypeError, ValueError):
        pass  # Invalid values, already reported


def read_imag_header(filename):
    """Header of an existing output.imag (DIMENSION, N_STATES, NR, DR, POTENTIAL, E)."""
    header = {}
    with open(filename, "rb") as f:
        for raw in f:
            tok = raw.decode(errors="ignore").split()
            if not tok:
                continue
            if tok[0] == "PSI":
                break
            header[tok[0]] = tok[1:]
    return header


MAX_FILE_NAME = 29  # MAX_OUTPUT_FILES_CHAR-1 in parameters.h: longer file names are truncated by the C code


@dataclass
class Run:
    """A run file: the imaginary-time stage (System + Imag), the real-time stage (Real + optional Light), or both.

    The imaginary-time stage is computed once; its output (imag_output) is reused by any number of real-time runs.
    For the real-time stage, the system (dimension, DR, NR, number of states, potential) is read from the header of
    imag_output if it exists, so a real-time run file only needs Real (and Light):
        Run(real=Real(...), light=Light(...), imag_output="output.imag").write_real()
    """
    system: Optional[System] = None
    imag: Optional[Imag] = None
    real: Optional[Real] = None
    light: Optional[Light] = None
    imag_output: Optional[str] = None  # output of the imaginary-time stage used by the real-time stage (default: imag.output, else output.imag),
                                       # as seen from the directory of params.real, where QuantumND_real runs

    # --------------------------------------------------------------------------------------------------------------
    def _imag_output(self):
        if self.imag_output:
            return self.imag_output
        return self.imag.output if isinstance(self.imag, Imag) else "output.imag"

    def _imag_output_path(self, base=""):
        """Location of imag_output seen from the current directory (imag_output is relative to the directory of params.real)."""
        path = self._imag_output()
        return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))

    def _check_imag(self, errors, warnings):
        """Imaginary-time stage: System and Imag sections."""
        if self.system is None or self.imag is None:
            errors.append("the imaginary-time stage needs system=System(...) and imag=Imag(...)")
            return None
        dim = self.system.dimension if isinstance(getattr(self.system, "dimension", None), int) else 1
        s = _check_object("System", self.system, System, dim, errors)
        im = _check_object("Imag", self.imag, Imag, dim, errors)
        try:
            if s["potential"] in _choices(System, "potential") and not s["potential"].endswith(f"_{dim}D"):
                warnings.append(f"potential {s['potential']} is a {s['potential'][-2:]} model, but dimension={dim}")
            if len(im["output"]) > MAX_FILE_NAME:
                errors.append(f"Imag: output '{im['output']}' is longer than {MAX_FILE_NAME} characters")
        except (KeyError, TypeError):
            pass
        return dict(dimension=dim, dr=s.get("dr"), nr=im.get("nr"), n_states=im.get("n_states"), potential=s.get("potential"),
                    source="System/Imag of the run file", s=s, im=im)

    def _reference(self, errors, warnings, base=""):
        """System seen by the real-time stage: header of the existing imaginary-time output, else the System/Imag sections."""
        path = self._imag_output_path(base)
        planned = None
        if self.system is not None and self.imag is not None:
            planned = self._check_imag([], [])  # errors of these sections are reported by the imaginary-time checks
        if os.path.exists(path):
            h = read_imag_header(path)
            ref = dict(dimension=int(h["DIMENSION"][0]), dr=[float(x) for x in h["DR"]], nr=[int(x) for x in h["NR"]],
                       n_states=int(h["N_STATES"][0]), potential=h["POTENTIAL"][0], source=path)
            if planned:  # The run file also describes the imaginary-time stage: is the existing output up to date?
                try:
                    if planned["dimension"] != ref["dimension"] or planned["nr"] != ref["nr"] or planned["potential"] != ref["potential"] \
                            or any(abs(a - b) > 1e-12 for a, b in zip(planned["dr"], ref["dr"])) or planned["n_states"] != ref["n_states"]:
                        warnings.append(f"{path} was computed with other System/Imag parameters than this run file: "
                                        f"the real-time run uses those of {path}; run the imaginary-time stage again if needed")
                except (KeyError, TypeError):
                    pass
            return ref
        if planned:
            warnings.append(f"{path} does not exist yet: the real-time stage is checked against System/Imag of the run file")
            return planned
        errors.append(f"{path} does not exist and the run file has no System/Imag: nothing to check the real-time stage against")
        return None

    def _check_real(self, errors, warnings, base=""):
        """Real-time stage: Real and Light sections, against the reference system (base: directory of params.real)."""
        if self.real is None:
            errors.append("the real-time stage needs real=Real(...)")
            return None
        ref = self._reference(errors, warnings, base)
        if ref is None:
            return None
        dim = ref["dimension"]
        re = _check_object("Real", self.real, Real, dim, errors)
        cl = [_check_object(f"Real.classical[{k}]", m, ClassicalMode, dim, errors) for k, m in enumerate(getattr(self.real, "classical", []))]
        lt = _check_object("Light", self.light, Light, dim, errors) if self.light is not None else None
        qm = [_check_object(f"Light.modes[{k}]", m, QuantumMode, dim, errors) for k, m in enumerate(self.light.modes)] if lt else []
        for k, m in enumerate(cl):  # Units: carriers and strengths from the given alternatives
            if m:
                _resolve_classical(m, f"Real.classical[{k}]", errors)
        for k, m in enumerate(qm):
            if m:
                _resolve_quantum(m, f"Light.modes[{k}]", errors)
        try:  # Consistency (checks needing a missing value are skipped)
            src = ref["source"]
            if len(self._imag_output()) > MAX_FILE_NAME:
                errors.append(f"imag_output '{self._imag_output()}' is longer than {MAX_FILE_NAME} characters")
            if len(re["coeffs"]) != len(re["states"]):
                errors.append(f"Real: {len(re['states'])} states but {len(re['coeffs'])} coefficients")
            if any(j > ref["n_states"] for j in re["states"]):
                errors.append(f"Real: states {re['states']} must be <= {ref['n_states']} (number of states of {src})")
            if any(a < b for a, b in zip(re["nr"], ref["nr"])):
                warnings.append(f"Real nr {re['nr']} is smaller than the imaginary-time nr {ref['nr']}: the eigenstates are cropped")
            if re["t_integration"] < re["dt"]:
                errors.append("Real: t_integration must be >= dt")
            if not re["r_mask"][0] < re["r_mask"][1]:
                errors.append("Real: r_mask needs R_min < R_max")
            if "Lz" in re["observables"] and dim < 2:
                errors.append("Real: Lz needs dimension >= 2")
            if "photon_number" in re["observables"] and not lt:
                errors.append("Real: photon_number needs quantum light")
            if lt and re["gauge"] == "velocity":
                for k, m in enumerate(qm):
                    if any(abs(complex(c).imag) > 1e-14 for c in m["polarization"]):
                        errors.append(f"Light: mode {k} has a complex polarization, not allowed in the velocity gauge (use real, linear polarizations)")
            if lt:
                import numpy as np
                nt = int(np.prod([m["fock_dim"] for m in qm]))
                if np.asarray(lt["state"]).size != nt:
                    errors.append(f"Light: state has {np.asarray(lt['state']).size} components, expected prod(fock_dim)={nt}")
                if len(lt["file"]) > MAX_FILE_NAME:
                    errors.append(f"Light: file '{lt['file']}' is longer than {MAX_FILE_NAME} characters")
            half_box = min(n * d for n, d in zip(re["nr"], ref["dr"])) / 2
            if half_box - re["cap"][1] < re["r_mask"][1]:
                errors.append(f"Real: the mask region (R_max={re['r_mask'][1]}) reaches the CAP (box half-width {half_box:.1f}, CAP width {re['cap'][1]})")
        except (KeyError, TypeError, ValueError):
            pass
        return dict(real=re, classical=cl, modes=qm, light=lt)

    def check(self):
        """Errors and warnings of every stage present in the run file."""
        errors, warnings = [], []
        if self.system is not None or self.imag is not None:
            self._check_imag(errors, warnings)
        if self.real is not None:
            self._check_real(errors, warnings)
        if self.system is None and self.imag is None and self.real is None:
            errors.append("empty run file")
        return errors, warnings

    @staticmethod
    def _report(errors, warnings):
        for w in warnings:
            print("WARNING:", w)
        if errors:
            sys.exit("Errors in the run file (nothing written):\n  " + "\n  ".join(errors))

    # --------------------------------------------------------------------------------------------------------------
    def write_imag(self, filename="params.imag"):
        """Write the parameters of the imaginary-time stage only."""
        errors, warnings = [], []
        v = self._check_imag(errors, warnings)
        self._report(errors, warnings)
        s, im = v["s"], v["im"]
        line = lambda key, *x: f"{key}\t" + "\t".join(str(y) for y in x) + "\n"
        with open(filename, "w") as f:
            f.write(line("OUTPUT_IMAG", im["output"]) + line("DIMENSION", s["dimension"]) + line("POTENTIAL", s["potential"]))
            f.write(line("DR", *s["dr"]) + line("NR", *im["nr"]) + line("N_STATES", im["n_states"]))
            f.write(line("INTEGRATOR", im["integrator"]) + line("DT", im["dt"]) + line("TINTEGRATION", im["t_integration"]))
        print(f"Wrote {filename}")

    def write_real(self, filename="params.real"):
        """Write the parameters of the real-time stage only (and the quantum-light file), checked against imag_output."""
        errors, warnings = [], []
        v = self._check_real(errors, warnings, os.path.dirname(filename))
        self._report(errors, warnings)
        re, cl, qm, lt = v["real"], v["classical"], v["modes"], v["light"]
        cplx = lambda z: f"{complex(z).real:.16g}{complex(z).imag:+.16g}j"
        line = lambda key, *x: f"{key}\t" + "\t".join(str(y) for y in x) + "\n"
        if os.path.dirname(filename):
            os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w") as f:
            f.write(line("OUTPUT_IMAG", self._imag_output()) + line("NR", *re["nr"]))
            f.write(line("J_STATES", *re["states"]) + line("COEFFS_STATES", *map(cplx, re["coeffs"])) + line("CAP", *re["cap"]))
            f.write(line("GAUGE", re["gauge"]) + line("INTEGRATOR", re["integrator"]) + line("DT", re["dt"]))
            f.write(line("TINTEGRATION", re["t_integration"]))
            if cl:  # One value per classical mode: the counts are inferred by the C code
                f.write(line("INTENSITY", *[m["intensity"] for m in cl]))
                if any(m["by_frequency"] for m in cl):  # FREQUENCY (a.u.) for all the modes as soon as one is given by its frequency
                    f.write(line("FREQUENCY", *[m["frequency"] for m in cl]))
                else:
                    f.write(line("LAMBDA", *[m["wavelength"] for m in cl]))
                for key, name in (("ELLIPTICITY", "ellipticity"), ("CEP", "cep"), ("ENVELOPE", "envelope"), ("DURATION", "duration"), ("DELAY", "delay")):
                    f.write(line(key, *[m[name] for m in cl]))
            if lt:
                from generate_quantum_light import write_quantum_light
                light_path = os.path.join(os.path.dirname(filename), lt["file"])  # Next to params.real
                write_quantum_light(light_path, [m["fock_dim"] for m in qm], [m["frequency"] for m in qm], [m["f0"] for m in qm],
                                    [m["phase"] for m in qm], [m["duration"] for m in qm], [m["delay"] for m in qm],
                                    [m["envelope"] for m in qm], [m["polarization"] for m in qm], lt["state"])
                f.write(line("OUTPUT_QUAN_LIGHT", lt["file"]))
            if re["observables"]:
                f.write(line("OBSERVABLES", *re["observables"]))
            f.write(line("DT_SAVE", re["dt_save"]) + line("P_MAX", *re["p_max"]) + line("R_MASK", *re["r_mask"]))
            f.write(line("DE", re["de"]) + line("NE", re["ne"]))
        print(f"Wrote {filename}")

    def write(self):
        """Write the parameter file of every stage present in the run file."""
        errors, warnings = self.check()
        self._report(errors, warnings)
        if self.system is not None and self.imag is not None:
            self.write_imag()
        if self.real is not None:
            self.write_real()


if __name__ == "__main__":
    if "--template" in sys.argv:
        stage = sys.argv[sys.argv.index("--template") + 1] if len(sys.argv) > sys.argv.index("--template") + 1 else "all"
        print(template(stage))
    else:
        show()
