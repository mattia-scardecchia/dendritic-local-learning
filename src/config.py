"""Presets for the learning experiments. Rates multiply minibatch means."""

from dataclasses import dataclass, replace
from math import sqrt


@dataclass(frozen=True)
class Config:
    """Network, protocol and learning parameters for one experiment."""

    n: int = 256  # Neurons per module
    r: int = 64   # Branches per neuron
    k: int = 62   # Synapses per branch
    layers: int = 1
    classes: int = 10
    state: str = "sign"
    method: str = "local"
    slope: float = 0.
    frozen: str | None = None  # Source of the fixed weights that select active branches
    gated: bool = False        # Modulate branch outputs with the input
    train_gates: bool = True
    input_strength: float = 0.125

    jd: float = 0.  # Self-coupling at the first epoch
    schedule: str = "fixed"
    anneal_epochs: int = 25

    teacher: str = "prototype"
    strength: float = 20.
    warmup: int = 0
    supervised: int = 2
    delay: int = 0

    distributed: bool = False  # Each neuron draws its own window and delay
    start_max: int = 9
    length_min: int = 1
    length_max: int = 10

    tau: float = 1.                  # Hidden step size during local training
    tau_output: float | None = None  # Output step size, or None to disable feedback
    steps: int = 2                   # Inference and BPTT
    dt: float = 1.                   # Step size for inference and BPTT

    ks: float = 0.99  # Stabilization threshold
    kr: float = 0.45  # Reachability threshold
    nu: float = 0.91  # Variance of the perturbation to each source state
    stabilize: bool = True
    reach: bool = True
    simplified: bool = False
    beta: float = 1.9  # Slope of the tanh surrogate for BPTT with sign states

    lr: float = 7.5             # multiply by sqrt(R) / K
    readout_lr: float = 0.03    # divide by sqrt(N)
    batch: int = 16
    epochs: int = 50

    binary: bool = False
    bits: int | None = None  # Precision of hidden weights, unbounded when None
    spacing: float = 0.
    width: float = 1.
    binary_readout: bool = False
    readout_spacing: float = 0.
    readout_width: float = 0.
    readout_factor: float = 0.

    def __post_init__(self):
        if self.method not in ("local", "bptt", "random") or self.state not in ("sign", "tanh"):
            raise ValueError("Choose local, bptt or random and sign or tanh states")
        if self.teacher not in ("prototype", "error") or self.schedule not in ("fixed", "first", "linear"):
            raise ValueError("Use a prototype or error teacher and a fixed, first or linear schedule")
        if min(self.layers, self.r, self.classes, self.batch, self.epochs, self.anneal_epochs) < 1:
            raise ValueError("Network sizes, batch size and epoch counts must be positive")
        if not 1 <= self.k < self.n:
            raise ValueError("Each branch needs 1 <= k < n. Set --k below --n")
        if not 0 <= self.slope <= 1 or self.nu < 0:
            raise ValueError("Use a slope in [0, 1] and a nonnegative variance")
        counts = (self.steps, self.warmup, self.supervised, self.delay, self.start_max)
        if min(counts) < 0 or min(self.dt, self.tau) <= 0:
            raise ValueError("Step counts must be nonnegative and step sizes positive")

        if self.layers > 1 and (not self.gated or self.teacher != "prototype"):
            raise ValueError("Chains use input gates and independent prototype teachers")
        if self.frozen not in (None, "initial", "random", "trained") or (self.frozen and (self.gated or self.slope)):
            raise ValueError("Frozen gates require an additive input and rectifiers. Choose initial, random or trained")

        if self.tau_output is not None:
            if not 0 < self.tau_output <= 1:
                raise ValueError("Use an output step size in (0, 1]")
            if self.method != "local" or self.teacher != "prototype" or self.distributed or self.gated or self.frozen:
                raise ValueError("The output loop requires local prototype learning with a shared window and additive input")
            if self.jd or self.warmup < 1:
                raise ValueError("The output loop requires zero self-coupling and at least one warmup step")

        if self.distributed:
            if self.method != "local" or self.gated or self.frozen or self.batch != 1:
                raise ValueError("Distributed updates require one image, local learning and an additive input without frozen gates")
            if not 1 <= self.length_min <= self.length_max:
                raise ValueError("Require 1 <= length_min <= length_max")

        if self.bits is not None and not self.binary:
            raise ValueError("Set hidden precision with the binary preset")
        if self.binary:
            if not self.gated or self.layers != 1 or self.state != "sign" or self.slope:
                raise ValueError("Binary synapses require a single input-gated module with sign states and rectifiers")
            if self.width <= 0 or (self.bits is not None and (not 1 <= self.bits <= 16 or self.spacing <= 0)):
                raise ValueError("Use a positive width and, for finite precision, 1–16 bits and a positive spacing")

        if self.binary_readout and not self.binary:
            raise ValueError("--binary-readout requires the binary preset")
        if self.binary_readout and (min(self.readout_width, self.readout_factor) <= 0
                                    or (self.bits is not None and self.readout_spacing <= 0)):
            raise ValueError("Use binary --bits 4 or supply --readout-width, --readout-factor and, for finite "
                             "precision, --readout-spacing")


PRESETS = ("benchmark", "gating", "coordinated", "delayed", "distributed",
           "error", "error-delayed", "error-distributed", "output-loop", "chain", "binary")

# Spacing and width in units of 1/sqrt(K). None denotes an unbounded hidden weight.
BINARY = {
    "local": {3: (.0720, .22), 4: (.0956, .82), 6: (.0382, 1.), 8: (.0175, 1.75), None: (0., 1.)},
    "bptt":  {3: (.0584, .16), 4: (.0422, .26), 6: (.0260, 1.63), 8: (.0072, 8.05), None: (0., 4.)},
}


def preset(name="benchmark", method="local", state="sign", n=256, r=None, k=62,
           dataset="cifar10", **overrides):
    """Choose paper settings for the method and protocol, then apply overrides.

    For example, preset("error") selects the error teacher's timing and rates.
    preset("benchmark", teacher="error") changes only the signal.
    """
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name}")
    if name not in ("benchmark", "gating", "chain", "binary") and method != "local":
        raise ValueError("Supervision and timing presets require local learning")
    if name != "output-loop" and "tau_output" in overrides:
        raise ValueError("--tau-output requires the output-loop preset")

    gated = name in ("chain", "binary")
    if r is None:
        r = 256 if gated or name == "gating" else 64
    if r < 1:
        raise ValueError("r must be positive")
    c = Config(method=method, state=state, n=n, r=r, k=k, gated=gated,
               input_strength=0. if gated else 1 / sqrt(r))

    if method == "random":
        c = replace(c, steps=0)
    elif method == "bptt":
        c = _bptt_settings(c, dataset)
    else:
        c = _local_settings(c, name)

    if name.endswith("distributed"):
        if c.teacher == "error":
            c = replace(c, strength=20., jd=.6 if state == "sign" else 2.49)
        # Scale the rates from batches of 16 to one image per update.
        c = replace(c, distributed=True, warmup=0, delay=10, steps=10, batch=1,
                    lr=c.lr / 16, readout_lr=c.readout_lr / 16)
    if name == "binary":
        overrides = _binary_defaults(c, overrides) | overrides
    return replace(c, **overrides)


def _bptt_settings(c, dataset):
    if c.state == "sign":
        lr = 141. if c.gated else 39.
    else:
        lr = 148.
        if not c.gated and c.k == 62:
            reduced = {
                ("cifar10", 256, 2): 37.,
                ("cifar10", 1024, 2): 37.,
                ("cifar10", 1024, 4): 74.,
                ("fashion-mnist", 256, 2): 74.,
            }
            lr = reduced.get((dataset, c.n, c.r), lr)
    return replace(c, lr=lr, beta=2.1 if c.gated else 1.9, steps=8, dt=.25)


def _local_settings(c, name):
    discrete = c.state == "sign"
    if c.gated:
        c = replace(c, steps=10 if name == "chain" else 2, nu=.96)
        if discrete:
            return replace(c, jd=.036, ks=.97, kr=.72, lr=1.8)
        return replace(c, jd=.58, ks=.99, kr=.36, lr=15.)

    if name == "output-loop":
        c = replace(c, warmup=10, supervised=10, delay=10, tau=.5, steps=10, dt=.5)
        if discrete:
            return replace(c, strength=6.41, tau_output=.5, ks=-.389, kr=.467, nu=.720, lr=12.9)
        return replace(c, strength=15.2, tau_output=1., ks=.566, kr=.447, nu=.138, lr=151.)

    if name.startswith("error"):
        coordinated = name == "error"
        if coordinated:
            tau, ks, kr = (.96, .74, .62) if discrete else (.84, .85, .55)
        else:
            tau, ks, kr = (.97, .61, .67) if discrete else (.98, .88, .53)
        window = round(5 / tau)
        return replace(c, teacher="error", steps=5, jd=.62 if discrete else 2.49,
                       strength=7.4 if discrete else 21.1, lr=11.5 if discrete else 188.,
                       nu=.35 if discrete else .16, tau=tau, ks=ks, kr=kr,
                       warmup=window, supervised=window, delay=0 if coordinated else window)

    if not discrete:
        c = replace(c, kr=.33, nu=.94, lr=2.2)
    if name in ("coordinated", "delayed", "distributed"):
        c = replace(c, steps=10, supervised=10, delay=10 if name == "delayed" else 0, jd=.3)
        if not discrete:
            c = replace(c, jd=2.08, ks=.987, kr=.376, nu=.90, lr=164.)
    return c


def _binary_defaults(c, overrides):
    bits = overrides.get("bits", 4)
    if c.method == "random" or c.state != "sign":
        raise ValueError("Binary presets use sign states and local learning or BPTT")
    if bits not in BINARY[c.method] and not {"spacing", "width"} <= overrides.keys():
        raise ValueError("Use --bits 3, 4, 6, 8 or unbounded. For other precisions supply --spacing and --width")

    spacing, width = BINARY[c.method].get(bits, (0., 0.))
    defaults = dict(binary=True, bits=bits, spacing=spacing, width=width)
    if c.method == "bptt" and bits is None:
        defaults["lr"] = 2 * c.lr
    if bits == 4:
        defaults.update(readout_spacing=.115 if c.method == "local" else .151,
                        readout_width=.6, readout_factor=301. if c.method == "local" else 6.4)
    return defaults
