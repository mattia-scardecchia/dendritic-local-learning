"""Dendritic recurrent networks.

Start with step for one training batch or infer for prediction.
Each module projects the same images into its own initial potentials.
Potentials f and states s = activation(c, f) have shape (layers, batch, neurons).
The network dictionary stores the weights between updates. For binary synapses,
visible converts the stored values to the signed weights used by the dynamics.
"""

from math import pi, sqrt

import jax
import jax.numpy as jnp
from jax import lax, random


def step(c, net, x, y, key, jd):
    """Train on one minibatch with the current epoch's self-coupling jd."""
    inputs = project(c, net, x)
    weights = visible(c, net)

    if c.method == "bptt":
        gradients = bptt_grad(c, weights, inputs, y, jd)
        return _update(c, net, gradients)

    if c.method == "random":
        state = activation(c, inputs)
    elif c.distributed:
        if len(x) != 1:
            raise ValueError("Distributed learning updates one image at a time")
        net, state = _distributed_step(c, net, inputs, y, key, jd)
    else:
        if c.tau_output is None:
            state = _supervised_state(c, weights, inputs, y, jd)
        else:
            state = _output_loop(c, weights, inputs, y)
            jd = 0.  # Output feedback replaces self-coupling and stays out of both margins.

        gradients = local_grad(c, weights, inputs, state, jd)
        net = _update(c, net, gradients)

    # The readout learns from the state reached on this batch, before any new relaxation.
    readout = readout_grad(c, weights, state, y)
    return _update(c, net, {"Wout": readout})


def _supervised_state(c, net, inputs, y, jd):
    """All neurons share a supervision window. Plasticity follows the optional delay."""
    end = c.warmup + c.supervised

    def body(i, f):
        supervised = (c.warmup <= i) & (i < end)
        signal = supervised * teacher(c, net, activation(c, f), y)
        return advance(c, net, f, inputs, jd, c.tau, signal)

    potentials = lax.fori_loop(0, end + c.delay, body, inputs)
    return activation(c, potentials)


def teacher(c, net, s, y):
    """Both teachers use the fixed class prototypes, independently of the trained readout."""
    prototypes = net["prototypes"]
    target = jax.nn.one_hot(y, c.classes)
    if c.teacher == "error":
        logits = s @ prototypes.swapaxes(-1, -2) / sqrt(c.n)
        target = target - jax.nn.softmax(logits)
    return c.strength * (target @ prototypes)


def local_grad(c, net, inputs, s, jd, mask=True):
    """Differentiate the margin losses with respect to the trainable synapses.

    Both terms target the signs of the state s at the time of plasticity.
    Stabilization uses s as its source. Reachability uses the initial state
    obtained by activating the projected input. Both sources stay fixed.
    """
    target = sign(s)
    batch_size = s.shape[1]

    def loss(weights):
        def term(source, threshold):
            drive, sensitivity_sq = _drive(c, net | weights, source, inputs, jd, response=True)
            variance = c.nu * sensitivity_sq
            denominator = jnp.sqrt(drive**2 + jnp.maximum(variance, 1e-6))
            if c.simplified:
                denominator = lax.stop_gradient(denominator)
            margin = target * drive / denominator

            # On the active part of the hinge, the constant threshold drops out of the gradient.
            active = (variance > 1e-6) & (margin <= threshold) & mask
            return -jnp.where(active, margin, 0.).sum() / batch_size

        stability = term(s, c.ks) if c.stabilize else 0.
        reachability = term(activation(c, inputs), c.kr) if c.reach else 0.
        return stability + reachability

    return jax.grad(loss)(_synapses(c, net))


def readout_grad(c, net, s, y):
    error = jax.nn.softmax(s @ net["Wout"]) - jax.nn.one_hot(y, c.classes)
    return (s.swapaxes(-1, -2) @ error) / len(y)


def infer(c, net, x, jd):
    """Return states and class scores for every module, without supervision."""
    weights = visible(c, net)
    inputs = project(c, weights, x)
    if c.tau_output is not None:
        state = _output_loop(c, weights, inputs)
    elif c.method == "random":
        state = activation(c, inputs)
    else:
        state = _relax(c, weights, inputs, jd)
    return state, state @ weights["Wout"]


def _relax(c, net, inputs, jd):
    # Recompute branch inputs in BPTT instead of storing a (batch, N, R, K) array per step.
    @jax.checkpoint
    def body(i, f):
        return advance(c, net, f, inputs, jd, c.dt)

    potentials = lax.fori_loop(0, c.steps, body, inputs)
    return activation(c, potentials)


def bptt_grad(c, net, inputs, y, jd):
    """Differentiate the last module's classification loss through the full relaxation."""
    def loss(weights):
        state = _relax(c, net | weights, inputs, jd)
        logits = state[-1] @ weights["Wout"][-1]
        return -(jax.nn.one_hot(y, c.classes) * jax.nn.log_softmax(logits)).sum() / len(y)

    return jax.grad(loss)(_synapses(c, net) | {"Wout": net["Wout"]})


def advance(c, net, f, inputs, jd, dt, signal=0.):
    """Advance potentials f by one synchronous step. Pass the network returned by visible."""
    drive = _drive(c, net, activation(c, f), inputs, jd)
    return (1 - dt) * f + dt * (drive + signal)


def activation(c, f):
    if c.state == "tanh":
        return jnp.tanh(f)
    if c.method == "bptt":
        # Use the sign in the forward pass and the tanh derivative in the backward pass.
        soft = jnp.tanh(c.beta * f)
        return sign(f) + (soft - lax.stop_gradient(soft))
    return sign(f)


def sign(x):
    return jnp.where(x >= 0, 1., -1.)


def project(c, net, x):
    return x @ net["Win"]


def _drive(c, net, s, inputs, jd, response=False):
    """Compute the drive without supervision and optionally its squared sensitivity.

    Self-coupling contributes to the drive. The sensitivity measures only the
    response to perturbations of other neurons, including those one layer below.
    """
    branch, slope = _branch_response(c, net, s)
    soma_weights = net["a"][:, None]

    gain = 1.
    if c.gated:
        gate_input = _branches(net["U"], net["u_idx"], inputs)
        if c.layers > 1:
            below = _branches(net["V"], net["v_idx"], s[:-1])
            gate_input = gate_input.at[1:].set((gate_input[1:] + below) / sqrt(2))
        gate = jnp.tanh(gate_input)
        norm = 1.1808024784  # Root mean square of 1 + tanh(Z) for standard normal Z.
        gain = (1 + gate) / norm

    recurrent = (soma_weights * gain * branch).sum(-1)
    drive = jd * s + recurrent + c.input_strength * inputs
    if not response:
        return drive

    sensitivity_sq = _response_norm(net["J"], net["idx"], soma_weights * gain * slope)
    if c.layers > 1:
        # Only the input gates carry perturbations from the preceding layer.
        factor = soma_weights[1:] * branch[1:] * (1 - gate[1:]**2) / (norm * sqrt(2))
        from_below = _response_norm(net["V"], net["v_idx"], factor)
        sensitivity_sq = sensitivity_sq.at[1:].add(from_below)
    return drive, sensitivity_sq


def _branch_response(c, net, s):
    """Return each branch's output and slope with respect to its recurrent input."""
    current = _branches(net["J"], net["idx"], s)
    # Center and scale the leaky rectifier for a standard normal input.
    mean = (1 - c.slope) / sqrt(2 * pi)
    std = sqrt((1 + c.slope**2) / 2 - mean**2)

    if c.frozen:
        # Fixed weights decide which branches conduct. The current still uses J.
        active = _branches(net["F"], net["idx"], s) > 0
        slope = active / std
        return current * slope, slope

    if c.binary:
        # Exactly cancelling binary summands can leave a small positive residual.
        tolerance = 4 * jnp.finfo(current.dtype).eps * sqrt(c.k)
        current = jnp.where(current > tolerance, current, 0.)

    rectified = jnp.maximum(current, 0.) + c.slope * jnp.minimum(current, 0.)
    slope = jnp.where(current > 0, 1., c.slope) / std
    return (rectified - mean) / std, slope


@jax.vmap
def _branches(w, idx, s):
    """Gather the sources of each branch and sum over its k synapses."""
    return (w * s[:, idx]).sum(-1)


def _response_norm(w, idx, factor):
    # Branches can share a source. Sum their responses before squaring.
    n = w.shape[1]

    def neuron(weights, indices, gains):
        if n <= 1024:
            dense = jnp.zeros((weights.shape[0], n), weights.dtype)
            rows = jnp.arange(weights.shape[0])[:, None]
            dense = dense.at[rows, indices].set(weights, unique_indices=True)
            response = gains @ dense
        else:
            # Avoid a dense N x R x N weight tensor in large networks.
            response = jnp.zeros((gains.shape[0], n), weights.dtype)
            response = response.at[:, indices].add(gains[..., None] * weights)
        return jnp.sum(response**2, axis=-1)

    by_neuron = jax.vmap(neuron, in_axes=(0, 0, 1), out_axes=1)
    return jax.vmap(by_neuron)(w, idx, factor)


def _distributed_step(c, net, inputs, y, key, jd):
    """Update each neuron's incoming weights as soon as its delay expires."""
    start, end, update = timing(c, key, 1)

    def body(i, carry):
        f, weights = carry
        supervised = (start <= i) & (i < end)
        signal = supervised * teacher(c, weights, activation(c, f), y)
        f = advance(c, weights, f, inputs, jd, c.tau, signal)

        # The new state is at time i + 1. Later steps already use the updated weights.
        due = update == i + 1
        gradients = local_grad(c, weights, inputs, activation(c, f), jd, due)
        return f, _update(c, weights, gradients)

    total = c.start_max + c.length_max + c.delay
    potentials, net = lax.fori_loop(0, total, body, (inputs, net))
    return net, activation(c, potentials)


def timing(c, key, batch):
    """Per neuron, sample the start, exclusive end and update time in completed steps."""
    start_key, length_key, delay_key = random.split(key, 3)
    shape = (batch, c.n)
    start = random.randint(start_key, shape, 0, c.start_max + 1)
    end = start + random.randint(length_key, shape, c.length_min, c.length_max + 1)
    delay = random.randint(delay_key, shape, 0, c.delay + 1)
    return start, end, end + delay


def _output_loop(c, net, inputs, y=None):
    """The output neurons feed back prototype mixtures. The trained readout is separate."""
    def body(i, carry):
        return advance_output(c, net, *carry, inputs, i, y)

    steps = c.steps if y is None else c.warmup + c.supervised + c.delay
    zeros = jnp.zeros((*inputs.shape[:-1], c.classes), inputs.dtype)
    f, _ = lax.fori_loop(0, steps, body, (inputs, zeros))
    return activation(c, f)


def advance_output(c, net, f, output, inputs, i, y=None):
    """Advance the hidden and output potentials at step i. Omit y at inference.

    Start at i = 0 with f = inputs and zero output potentials of shape
    (layers, batch, classes). Each step reads the newly updated hidden state.
    """
    prototypes = net["prototypes"]
    target = jax.nn.softmax(4 * output)
    if y is not None:
        on = (c.warmup <= i) & (i < c.warmup + c.supervised)
        target = jnp.where(on, jax.nn.one_hot(y, c.classes), target)
    # No feedback until the output neurons have read the first updated state.
    signal = jnp.where(i == 0, 0., c.strength * (target @ prototypes))
    step_size = c.dt if y is None else c.tau
    f = advance(c, net, f, inputs, 0., step_size, signal)
    overlaps = activation(c, f) @ prototypes.swapaxes(-1, -2) / sqrt(c.n)
    output = (1 - c.tau_output) * output + c.tau_output * overlaps
    return f, output


def init(c, key, dim, gates=None):
    """Initialize a network for dim input features.

    Each branch has a fixed soma weight a and k recurrent synapses J.
    idx selects the sources of J. Input gates use U for projected inputs and
    V for states from the preceding module, each with its own source indices.
    """
    keys = iter(random.split(key, 12))
    layers, n, r, k = c.layers, c.n, c.r, c.k
    shape = (layers, n, r, k)
    order = random.uniform(next(keys), shape[:3]).argsort(axis=-1)
    net = dict(
        a=jnp.where(order < r // 2, 1., -1.) / r,
        Win=random.normal(next(keys), (layers, dim, n)) / sqrt(dim),
        prototypes=sign(random.normal(next(keys), (layers, c.classes, n))),
        Wout=random.normal(next(keys), (layers, n, c.classes)) / sqrt(n),
        idx=_indices(next(keys), layers, c, True),
        J=random.normal(next(keys), shape) / sqrt(k),
    )

    if c.frozen == "trained":
        if gates is None:
            raise ValueError("Supply the saved network as gates=(config, weights)")
        config, source = gates
        if (config.method == "random" or config.gated or config.frozen
                or config.slope or config.state != c.state):
            raise ValueError("Use a trained rectifier network with matching states and an additive input")
        if not all(jnp.array_equal(net[name], source[name]) for name in ("Win", "idx")):
            raise ValueError("Use matching inputs and connectivity (same sizes and seed)")
        net["F"] = source["J"]
    elif c.frozen:
        net["F"] = random.normal(next(keys), shape) / sqrt(k) if c.frozen == "random" else net["J"]

    if c.gated:
        net["u_idx"] = _indices(next(keys), layers, c, False)
        net["U"] = random.normal(next(keys), shape) / sqrt(k)
        if layers > 1:
            net["v_idx"] = _indices(next(keys), layers - 1, c, False)
            net["V"] = random.normal(next(keys), net["v_idx"].shape) / sqrt(k)

    if c.binary and c.bits is not None:
        for name in ("J", "U"):
            net[name] = _quantize(net[name], c.spacing / sqrt(k), c.bits)
        if c.binary_readout:
            net["Wout"] = _quantize(net["Wout"], c.readout_spacing / sqrt(n), c.bits)
    return net


def _indices(key, layers, c, recurrent):
    # Sampling in blocks avoids a full (layers, neurons, branches, neurons) allocation.
    def sample(i):
        scores = random.uniform(random.fold_in(key, i), (c.r, c.n))
        if recurrent:
            scores = scores.at[:, i % c.n].set(-1.)
        return lax.top_k(scores, c.k)[1]

    idx = lax.map(sample, jnp.arange(layers * c.n), batch_size=min(c.n, 64))
    return idx.reshape(layers, c.n, c.r, c.k)


def visible(c, net):
    """For the dynamics and readout, divide each binary sign by the square root of its fan-in."""
    if not c.binary:
        return net
    weights = {name: sign(net[name]) / sqrt(c.k) for name in ("J", "U")}
    if c.binary_readout:
        weights["Wout"] = sign(net["Wout"]) / sqrt(c.n)
    return net | weights


def _synapses(c, net):
    names = ("J", "U", "V") if c.gated and c.train_gates else ("J",)
    return {name: net[name] for name in names if name in net}


def _update(c, net, grads):
    """Apply gradients computed with visible weights to the stored weights."""
    updated = net.copy()
    for name, grad in grads.items():
        readout = name == "Wout"
        rate = c.readout_lr / sqrt(c.n) if readout else c.lr * sqrt(c.r) / c.k
        weight = net[name]
        delta = -rate * grad

        if not c.binary or (readout and not c.binary_readout):
            updated[name] = weight + delta
            continue

        # A binary weight is harder to flip as its hidden value moves away from zero.
        width = c.readout_width / sqrt(c.n) if readout else c.width / sqrt(c.k)
        if readout:
            delta = delta * c.readout_factor
        delta = delta / jnp.cosh(weight / width)**2
        if c.bits is None:
            updated[name] = weight + delta
        else:
            spacing = c.readout_spacing / sqrt(c.n) if readout else c.spacing / sqrt(c.k)
            updated[name] = _quantize(weight, spacing, c.bits, delta)
    return updated


def _quantize(w, spacing, bits, delta=0.):
    """Store half-integer levels and round each update to a whole number of steps."""
    limit = 2 ** (bits - 1)
    level = jnp.round(w / spacing - .5) + jnp.round(delta / spacing)
    level = jnp.clip(level, -limit, limit - 1)
    return (level + .5) * spacing
