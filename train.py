"""Train, compare, or evaluate small models. Only PyTorch + the standard library."""

import argparse
import csv
from dataclasses import asdict, fields, replace
from datetime import datetime
import json
import math
from pathlib import Path
import platform
import random
import time

import torch
from torch.nn import functional as F

from model import ModelConfig, ToyGPT
from tasks import Facts, Links, TaskConfig, make_task


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    descriptions = {
        "layers": "stored core layers; prelude/coda are additional",
        "mixers": "core pattern, e.g. gdn,gdn,gdn,full (requires layers >= 4)",
        "causal": "causal protocol; --no-causal enables the blog's set protocol",
        "carry": "connection between core passes: residual, inject, gated",
        "experts": "1 for a dense MLP, >1 for top-k sparse MoE",
        "conv_size": "causal short convolution in delta mixers; 0 disables it",
        "facts": "number of random training facts (evaluate all of them)",
        "heldout": "unseen random facts, used only as a leakage control",
        "data_seed": "fixed fact table / graph evaluation seed, separate from training",
    }
    for cls in (TaskConfig, ModelConfig):
        group = p.add_argument_group(cls.__name__)
        for field in fields(cls):
            options = {"default": field.default, "help": descriptions.get(field.name, field.name.replace("_", " "))}
            if isinstance(field.default, bool):
                options["action"] = argparse.BooleanOptionalAction
            else:
                options["type"] = type(field.default)
            group.add_argument("--" + field.name.replace("_", "-"), **options)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16, help="physical batch size for training and evaluation")
    p.add_argument("--accumulation", type=int, default=8, help="microbatches per optimizer step; effective batch = batch-size * accumulation")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--aux-weight", type=float, default=0.01, help="MoE load balancing coefficient")
    p.add_argument("--curriculum", type=float, default=0.6, help="fraction of training to ramp links from min(2, max-hops) to max-hops; 0 disables")
    p.add_argument("--loop-range", type=int, nargs=2, metavar=("MIN", "MAX"), help="sample training loops uniformly in this inclusive range")
    p.add_argument("--eval-loops", type=int, nargs="+", help="also evaluate these loop counts, on identical examples")
    p.add_argument("--eval-hops", type=int, nargs="+", help="default: every hop from 1 to min(2*max-hops, symbols-1)")
    p.add_argument("--eval-size", type=int, default=256, help="fresh graphs per hop; facts always evaluates the entire table")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1, help="small CPU models usually prefer 1-4 threads")
    p.add_argument("--device", default="cpu")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--out", type=Path, help="output directory; default is a new timestamped directory in runs/")
    p.add_argument("--suite", choices=("loop", "mixers", "moe"), help="run a small controlled comparison and write comparison.csv")
    p.add_argument("--load", type=Path, help="evaluate a checkpoint; task/model configs come from the checkpoint")
    return p


def to_device(inputs, device):
    return {key: value.to(device) for key, value in inputs.items()}


@torch.no_grad()
def score(model, inputs, targets, *, device, batch_size, loops):
    correct, nll = 0, 0.0
    for start in range(0, len(targets), batch_size):
        batch = {key: value[start:start + batch_size] for key, value in inputs.items()}
        y = targets[start:start + batch_size].to(device)
        logits, _ = model(to_device(batch, device), loops=loops)
        nll += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(dim=-1) == y).sum().item()
    return {"accuracy": correct / len(targets), "loss": nll / len(targets), "examples": len(targets)}


def average(scores):
    count = sum(s["examples"] for s in scores)
    return {key: sum(s[key] * s["examples"] for s in scores) / count
            for key in ("accuracy", "loss", "terminal_guess_accuracy") if key in scores[0]}


def evaluate(model, task, args, loops):
    was_training = model.training
    model.eval()
    options = {"device": args.device, "batch_size": args.batch_size, "loops": loops}
    try:
        if isinstance(task, Links):
            config = task.config
            hops = args.eval_hops or list(range(1, min(2 * config.max_hops, config.symbols - 1) + 1))
            if any(not 1 <= h < config.symbols for h in hops):
                raise ValueError("eval-hops must be in [1, symbols - 1]")
            by_hop = {}
            for h in sorted(set(hops)):
                generator = torch.Generator().manual_seed(config.data_seed + 100_000 + h)
                inputs, targets = task.batch(args.eval_size, generator, hops=h)
                by_hop[h] = score(model, inputs, targets, **options)
                by_hop[h]["terminal_guess_accuracy"] = task.terminal_guess_accuracy(inputs)
            reach = 0
            while reach + 1 in by_hop and by_hop[reach + 1]["accuracy"] >= 0.9:
                reach += 1
            result = {"by_hop": by_hop, "reach90": reach}
            for label, selected in (("id", [s for h, s in by_hop.items() if h <= config.max_hops]),
                                    ("ood", [s for h, s in by_hop.items() if h > config.max_hops])):
                if selected:
                    result[label] = average(selected)
        else:
            seen = score(model, *task.examples("seen"), **options)
            unseen = score(model, *task.examples("unseen"), **options)
            chance = 1 / task.config.symbols
            parameters = model.size()["parameters"]
            result = {
                "seen": seen, "unseen": unseen,
                "correct_facts": round(seen["accuracy"] * task.config.facts),
                "chance_corrected_facts_estimate": task.config.facts * max(0, (seen["accuracy"] - chance) / (1 - chance)),
                "bits_per_parameter_nll": task.config.facts * max(0, math.log2(task.config.symbols) - seen["loss"] / math.log(2)) / parameters,
            }
        return result
    finally:
        model.train(was_training)


def train(model, task, args, directory):
    generator = torch.Generator().manual_seed(args.seed + 10_000)
    loop_rng = random.Random(args.seed + 20_000)
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    warmup = max(1, min(40, args.steps // 10))
    total_time, examples, tokens, loop_sum = 0.0, 0, 0, 0
    totals = {"loss": 0.0, "accuracy": 0.0, "auxiliary": 0.0}
    model.train()
    with (directory / "metrics.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            start = time.perf_counter()
            factor = min(1, step / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - 1) / max(1, args.steps - 1))))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor
            fraction = min(1, step / max(1, args.steps * args.curriculum)) if args.curriculum else 1
            # Include two-hop examples from the start: training only one-hop
            # retrieval can lock the model into a direct-copy shortcut.
            minimum = min(2, task.config.max_hops)
            maximum = minimum + int((task.config.max_hops - minimum) * fraction)
            loops = loop_rng.randint(*args.loop_range) if args.loop_range else model.config.loops
            loop_sum += loops
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.accumulation):
                if isinstance(task, Links):
                    inputs, targets = task.batch(args.batch_size, generator, max_hops=maximum)
                else:
                    inputs, targets = task.batch(args.batch_size, generator)
                inputs, targets = to_device(inputs, args.device), targets.to(args.device)
                logits, auxiliary = model(inputs, loops=loops)
                loss = F.cross_entropy(logits, targets)
                ((loss + args.aux_weight * auxiliary) / args.accumulation).backward()
                totals["loss"] += loss.item() / args.accumulation
                totals["accuracy"] += (logits.argmax(-1) == targets).float().mean().item() / args.accumulation
                totals["auxiliary"] += auxiliary.item() / args.accumulation
                examples += args.batch_size
                if isinstance(task, Links):
                    tokens += inputs["valid"].sum().item() + args.batch_size
                else:
                    tokens += args.batch_size * task.seq_len
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize()
            total_time += time.perf_counter() - start
            if step % args.log_every == 0 or step == args.steps:
                count = (step - 1) % args.log_every + 1
                row = {"step": step, **{key: value / count for key, value in totals.items()},
                       "lr": optimizer.param_groups[0]["lr"], "gradient_norm": norm.item(),
                       "train_seconds": total_time}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"  step {step:5d}  loss {row['loss']:.3f}  train_acc {row['accuracy']:.3f}  {total_time:.1f}s", flush=True)
                totals = dict.fromkeys(totals, 0.0)
    return {"train_seconds": total_time, "examples_per_second": examples / total_time,
            "valid_tokens_per_second": tokens / total_time,
            "training_examples": examples, "training_tokens": tokens,
            "effective_batch_size": args.batch_size * args.accumulation,
            "mean_applied_layers": model.config.prelude + model.config.coda + model.config.layers * loop_sum / args.steps}


def run(args, model_config, task_config, directory, name="single", checkpoint=None):
    directory.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    table = (checkpoint["subjects"], checkpoint["answers"]) if checkpoint is not None and task_config.task == "facts" else None
    task = make_task(task_config, table)
    model = ToyGPT(model_config, task_config).to(args.device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    size = model.size()
    print(f"{name}: {size['parameters']:,} parameters, {size['weight_mib']:.2f} MiB, "
          f"{size['stored_layers']} stored / {size['applied_layers']} applied layers", flush=True)
    timing = train(model, task, args, directory) if checkpoint is None else {}
    if checkpoint is None:
        saved = {"model": model.state_dict(), "model_config": asdict(model_config), "task_config": asdict(task_config)}
        if isinstance(task, Facts):
            saved.update(subjects=task.subjects, answers=task.answers)
        torch.save(saved, directory / "model.pt")
    start = time.perf_counter()
    evaluations = {}
    for loops in sorted(set([model_config.loops] + (args.eval_loops or []))):
        metrics = evaluate(model, task, args, loops)
        evaluations[loops] = metrics
        primary = metrics.get("seen", metrics.get("id", metrics.get("ood")))
        control = metrics.get("unseen", metrics.get("ood"))
        extra = f"  {'unseen' if isinstance(task, Facts) else 'ood'}_acc {control['accuracy']:.3f}" if control else ""
        print(f"  eval loops={loops}: loss {primary['loss']:.3f}  accuracy {primary['accuracy']:.3f}{extra}", flush=True)
    result = {
        "name": name, "model_config": asdict(model_config), "task_config": asdict(task_config),
        "training_config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "environment": {"torch": str(torch.__version__), "python": platform.python_version(),
                        "device": args.device, "threads": torch.get_num_threads()},
        "size": size, "timing": {**timing, "eval_seconds": time.perf_counter() - start},
        "chance_accuracy": 1 / task_config.symbols, "evaluation": evaluations,
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def experiments(base, suite):
    if suite == "loop":
        return [("shallow", replace(base, loops=1)), ("looped", replace(base, loops=4)),
                ("deep", replace(base, layers=base.layers * 4, loops=1))]
    if suite == "mixers":
        patterns = ["full", "swa", "gdn", "kda", "gdn2", "deltaproduct",
                    "gdn,full", "kda,full", "gdn2,full", "deltaproduct,full"]
        # Remove outer full layers, making pure and hybrid architectures explicit.
        return [(pattern.replace(",", "+"), replace(base, mixers=pattern, prelude=0, coda=0)) for pattern in patterns]
    if suite == "moe":
        return [(f"experts{n}", replace(base, experts=n, top_k=min(base.top_k, n))) for n in (1, 4, 8)]
    return [("single", base)]


def main():
    p = parser()
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.accumulation, args.eval_size, args.threads, args.log_every) < 1:
        p.error("steps, batch-size, accumulation, eval-size, threads and log-every must be positive")
    if args.lr <= 0 or min(args.weight_decay, args.aux_weight) < 0 or not 0 <= args.curriculum <= 1:
        p.error("invalid learning rate, regularization or curriculum")
    if args.loop_range and not 1 <= args.loop_range[0] <= args.loop_range[1]:
        p.error("loop-range must satisfy 1 <= MIN <= MAX")
    if args.eval_loops and min(args.eval_loops) < 1:
        p.error("eval-loops must be positive")
    torch.set_num_threads(args.threads)
    checkpoint = None
    try:
        if args.load:
            if args.suite:
                p.error("--load cannot be combined with --suite")
            checkpoint = torch.load(args.load, map_location="cpu", weights_only=True)
            model_config, task_config = ModelConfig(**checkpoint["model_config"]), TaskConfig(**checkpoint["task_config"])
        else:
            model_config = ModelConfig(**{field.name: getattr(args, field.name) for field in fields(ModelConfig)})
            task_config = TaskConfig(**{field.name: getattr(args, field.name) for field in fields(TaskConfig)})
        configs = experiments(model_config, args.suite)
    except ValueError as error:
        p.error(str(error))
    if args.eval_hops and any(not 1 <= h < task_config.symbols for h in args.eval_hops):
        p.error("eval-hops must be in [1, symbols - 1]")
    root = args.out or Path("runs") / f"{task_config.task}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    if root.exists():
        p.error(f"output directory already exists: {root}")
    results = []
    for name, config in configs:
        directory = root / name if args.suite else root
        results.append(run(args, config, task_config, directory, name, checkpoint))
    if args.suite:
        rows = []
        for result in results:
            evaluation = result["evaluation"][result["model_config"]["loops"]]
            primary = evaluation.get("seen", evaluation.get("id", evaluation.get("ood")))
            rows.append({"name": result["name"], "parameters": result["size"]["parameters"],
                         "active_parameters_estimate": result["size"]["active_parameters_estimate"],
                         "applied_layers": result["size"]["applied_layers"], **primary,
                         "train_seconds": result["timing"]["train_seconds"],
                         "valid_tokens_per_second": result["timing"]["valid_tokens_per_second"]})
        with (root / "comparison.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print("\nname                 params   depth    accuracy    seconds")
        for row in rows:
            print(f"{row['name']:20s} {row['parameters']:8d} {row['applied_layers']:5d} {row['accuracy']:11.3f} {row['train_seconds']:10.1f}")
    print(f"Results: {root}", flush=True)


if __name__ == "__main__":
    main()
