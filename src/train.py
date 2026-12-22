"""Train and evaluate a dendritic network on CIFAR-10 or Fashion-MNIST."""

import argparse
import json
from dataclasses import asdict, fields

import jax
import jax.numpy as jnp
import numpy as np

from . import model
from .config import PRESETS, Config, preset

DATASETS = {
    "cifar10": ("uoft-cs/cifar10", "img"),
    "fashion-mnist": ("zalando-datasets/fashion_mnist", "image"),
}


def train(c, x, y, seed=0, gates_from=None, verbose=False):
    """Initialize a network and train it on full minibatches of (features, labels)."""
    _check_data(c, x, y)
    key, init_key = jax.random.split(jax.random.key(seed))
    gates = load(gates_from) if gates_from else None
    net = model.init(c, init_key, x.shape[1], gates)

    batches = len(x) // c.batch
    if not batches:
        raise ValueError("Need at least one full training batch")

    @jax.jit
    def train_epoch(net, x, y, key, jd):
        shuffle_key, timing_key = jax.random.split(key)
        order = jax.random.permutation(shuffle_key, len(x))
        indices = order[:batches * c.batch].reshape(batches, c.batch)
        keys = jax.random.split(timing_key, batches)

        def update(net, batch):
            rows, batch_key = batch
            return model.step(c, net, x[rows], y[rows], batch_key, jd), None

        trained, _ = jax.lax.scan(update, net, (indices, keys))
        return trained

    for epoch in range(1, c.epochs + 1):
        key, epoch_key = jax.random.split(key)
        net = train_epoch(net, x, y, epoch_key, self_coupling(c, epoch))
        if verbose:
            jax.block_until_ready(net)
            print(f"Epoch {epoch}/{c.epochs}", flush=True)
    return net


def self_coupling(c, epoch):
    """Self-coupling for both learning and inference, starting at epoch 1."""
    if c.schedule == "first":
        return c.jd if epoch == 1 else 0.
    if c.schedule == "linear":
        return c.jd * max(0., 1 - (epoch - 1) / c.anneal_epochs)
    return c.jd


def evaluate(c, net, x, y):
    """Fraction misclassified by the last module and, for local learning, each readout."""
    _check_data(c, x, y)
    jd = self_coupling(c, c.epochs)

    @jax.jit
    def predict(net, batch):
        states, logits = model.infer(c, net, batch, jd)
        predictions = logits.argmax(axis=-1)
        if c.method == "local":
            frozen = states[-1] @ net["prototypes"][-1].T
            predictions = jnp.vstack((frozen.argmax(axis=-1), predictions))
        return predictions

    # Each row is a module's readout. Local learning prepends the final prototype readout.
    batches = [predict(net, x[i:i + 16]) for i in range(0, len(x), 16)]
    predictions = np.concatenate(batches, axis=1)
    errors = (predictions != np.asarray(y)).mean(axis=1)
    result = {"test_error": float(errors[-1])}
    if c.method == "local":
        result["frozen_error"] = float(errors[0])
        if c.layers > 1:
            result["module_errors"] = errors[1:].tolist()
    return result


def endpoints(c, net, x, y):
    """Fig. 3C–D. Count the endpoints for the first 100 test images of each class."""
    _check_endpoints(c)
    labels = np.asarray(y)
    ids = np.concatenate([np.flatnonzero(labels == i)[:100] for i in range(c.classes)])

    @jax.jit
    def classify(net, batch):
        net = model.visible(c, net)
        inputs = model.project(c, net, batch)
        jd = self_coupling(c, c.epochs)

        def advance(f, _):
            f = model.advance(c, net, f, inputs, jd, c.dt)
            return f, model.activation(c, f)[0]

        _, states = jax.lax.scan(advance, inputs, None, length=256)
        # A match one step back is a fixed point. Longer returns reveal cycles up to period 64.
        repeat = jnp.all(states[-65:-1] == states[-1], axis=-1)
        overlap = states[-1] @ net["prototypes"][0].T
        return repeat[-1], repeat.any(axis=0), overlap

    batches = [classify(net, x[ids[i:i + 16]]) for i in range(0, len(ids), 16)]
    fixed, repeat, overlap = map(np.concatenate, zip(*batches))
    prototype = fixed & (overlap.max(axis=1) == c.n)
    reversed_prototype = fixed & ~prototype & (overlap.min(axis=1) == -c.n)
    correct = prototype & (overlap[np.arange(len(ids)), labels[ids]] == c.n)
    return {
        "prototype": int(prototype.sum()),
        "reversed": int(reversed_prototype.sum()),
        "other_fixed": int((fixed & ~prototype & ~reversed_prototype).sum()),
        "cycle": int((repeat & ~fixed).sum()),
        "unresolved": int((~repeat).sum()),
        "correct_given_prototype": float(correct.sum() / prototype.sum()) if prototype.any() else None,
    }


def load_data(dataset, limit=None):
    """Return (x, y) per split. Standardize each feature using only training images."""
    from datasets import load_dataset

    name, column = DATASETS[dataset]
    data = load_dataset(name).with_format("numpy", columns=[column, "label"])

    def split(name):
        batch = data[name][:limit]
        y = jnp.asarray(batch["label"], jnp.int32)
        x = batch[column].astype(np.float32).reshape(len(y), -1) / 255.
        return jnp.asarray(x), y

    train_x, train_y = split("train")
    test_x, test_y = split("test")
    mean, std = train_x.mean(axis=0), train_x.std(axis=0)
    std = jnp.where(std < 1e-8, 1., std)
    return ((train_x - mean) / std, train_y), ((test_x - mean) / std, test_y)


def _check_data(c, x, y):
    if x.ndim != 2 or not len(x) or y.shape != (len(x),):
        raise ValueError("Expected a feature matrix and one label per example")
    if not jnp.issubdtype(y.dtype, jnp.integer) or jnp.any((y < 0) | (y >= c.classes)):
        raise ValueError(f"Labels must be integers between 0 and {c.classes - 1}")


def save(path, c, net):
    with open(path, "wb") as file:
        np.savez(file, config=json.dumps(asdict(c)), **net)
    return path


def load(path):
    """Restore the configuration and stored weights, including binary hidden values."""
    with np.load(path, allow_pickle=False) as data:
        c = Config(**json.loads(data["config"].item()))
        return c, {k: jnp.asarray(data[k]) for k in data if k != "config"}


def main():
    parser, args, c = _parse_args()
    settings = {"dataset": args.dataset, "limit": args.limit, "seed": args.seed, **asdict(c)}
    print(json.dumps(settings), flush=True)

    (x, y), test = load_data(args.dataset, args.limit)
    try:
        net = train(c, x, y, args.seed, args.gates_from, verbose=True)
        if args.save:
            save(args.save, c, net)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(evaluate(c, net, *test)), flush=True)
    if args.endpoints:
        print(json.dumps(endpoints(c, net, *test)))


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s [preset] [options]", allow_abbrev=False)
    parser.add_argument("preset", choices=PRESETS, nargs="?", default="benchmark")
    parser.add_argument("--dataset", choices=DATASETS, default="cifar10")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use at most this many images from each split")
    parser.add_argument("--save", metavar="FILE")
    parser.add_argument("--gates-from", metavar="FILE", help="freeze branch gates from a saved network")
    parser.add_argument("--endpoints", action="store_true", help="count endpoints as in Fig. 3")

    # Only explicit flags should override the preset's values.
    overrides = parser.add_argument_group("preset overrides")
    types = {
        "bits": lambda value: None if value == "unbounded" else int(value),
        "frozen": str,
        "tau_output": float,
    }
    for field in fields(Config):
        if field.name == "classes":
            continue
        option = "--" + field.name.replace("_", "-")
        if field.type is bool:
            overrides.add_argument(option, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        else:
            overrides.add_argument(option, type=types.get(field.name, field.type), default=argparse.SUPPRESS)

    args = parser.parse_args()
    settings = {f.name: getattr(args, f.name) for f in fields(Config) if hasattr(args, f.name)}
    if args.gates_from:
        if settings.get("frozen", "trained") != "trained":
            parser.error("--gates-from requires trained gates")
        settings["frozen"] = "trained"
    if settings.get("frozen") == "trained" and not args.gates_from:
        parser.error("--frozen trained requires --gates-from FILE")
    if settings.get("method", "local") != "local" and "teacher" in settings:
        parser.error("--teacher applies only to local learning")

    try:
        c = preset(args.preset, dataset=args.dataset, **settings)
        if args.endpoints:
            _check_endpoints(c)
    except ValueError as exc:
        parser.error(str(exc))
    if args.limit is not None and args.limit < c.batch:
        parser.error("--limit must allow at least one full batch")
    return parser, args, c


def _check_endpoints(c):
    if c.state != "sign" or c.dt != 1 or c.layers != 1 or c.tau_output is not None:
        raise ValueError("--endpoints requires one sign module with --dt 1 and no output loop")


if __name__ == "__main__":
    main()
