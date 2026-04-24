"""BioReg-CL: Biologically-inspired Regularization for Continual Learning."""

import argparse
import json
import logging
import time
import yaml
import torch
import random
import numpy as np
from pathlib import Path


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description="BioReg-CL")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--eval_mode", type=str, default="cil",
                        choices=["cil", "til"],
                        help="cil: cumulative test set; til: per-task test set")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--overrides", nargs="*", default=[],
                        help="Config overrides as key=value pairs, e.g. method.lambda_reg=2.0")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def apply_overrides(config: dict, overrides: list[str]):
    """Apply command-line overrides like 'method.lambda_reg=2.0' to config dict."""
    for override in overrides:
        key, value = override.split("=", 1)
        parts = key.split(".")
        d = config
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        try:
            d[parts[-1]] = yaml.safe_load(value)
        except yaml.YAMLError:
            d[parts[-1]] = value


def setup_logging(output_dir: Path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "train.log"),
        ],
    )


def main():
    args = parse_args()
    config = load_config(args.config)
    apply_overrides(config, args.overrides)
    set_seed(args.seed)

    output_dir = Path(args.output_dir) / config.get("experiment_name", "default") / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)
    logger = logging.getLogger("main")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device} | Seed: {args.seed} | Eval: {args.eval_mode}")

    # Save config
    with open(output_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    # W&B (optional)
    if args.wandb:
        import wandb
        wandb.init(project="bioreg-cl", config=config, name=output_dir.name)

    # Build dataset
    from datasets.builder import build_benchmark
    benchmark = build_benchmark(config["dataset"])

    # Build model
    from models.builder import build_model
    model = build_model(config["model"], num_classes=benchmark.n_classes)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {config['model']['name']} | Trainable params: {n_params:,}")

    # Build method
    from methods.builder import build_method
    method = build_method(config["method"], model=model, device=device)
    logger.info(f"Method: {config['method']['name']}")

    # Training loop
    from utils.metrics import MetricTracker
    tracker = MetricTracker(n_tasks=benchmark.n_tasks)
    total_start = time.time()

    for task_id, (train_set, test_set) in enumerate(benchmark):
        logger.info(f"{'='*60}")
        logger.info(f"Task {task_id + 1} / {benchmark.n_tasks}")
        logger.info(f"{'='*60}")

        task_start = time.time()
        method.train_task(task_id, train_set, config.get("training", {}))
        task_time = time.time() - task_start

        # Evaluate
        if args.eval_mode == "cil":
            cumulative_test = benchmark.get_cumulative_test_set(task_id)
            acc = method.evaluate(task_id, cumulative_test)
            tracker.update(task_id, task_id, acc)
            logger.info(f"  CIL accuracy (all {(task_id+1)*benchmark.classes_per_task} classes): {acc:.2f}%")
        else:
            for eval_task_id in range(task_id + 1):
                acc = method.evaluate(eval_task_id, benchmark.get_test_set(eval_task_id))
                tracker.update(task_id, eval_task_id, acc)
                logger.info(f"  Task {eval_task_id+1} accuracy: {acc:.2f}%")

        method.after_task(task_id)
        logger.info(f"  Task {task_id+1} wall-clock: {task_time:.1f}s")

        if args.wandb:
            import wandb
            wandb.log({"task": task_id + 1, "task_time_s": task_time})

    total_time = time.time() - total_start

    # Report
    results = tracker.compute_metrics()
    results["total_time_s"] = total_time
    results["seed"] = args.seed
    results["eval_mode"] = args.eval_mode

    logger.info(f"{'='*60}")
    logger.info("Final Results:")
    logger.info(f"  Average Accuracy:   {results['avg_accuracy']:.2f}%")
    logger.info(f"  Average Forgetting: {results['avg_forgetting']:.2f}%")
    logger.info(f"  Last Accuracy:      {results['last_accuracy']:.2f}%")
    logger.info(f"  Total Time:         {total_time:.1f}s")
    logger.info(f"{'='*60}")

    tracker.save(output_dir / "metrics.json")

    # Also save summary as plain JSON for easy aggregation
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump({k: v for k, v in results.items() if k != "accuracy_matrix"}, f, indent=2)

    logger.info(f"Results saved to {output_dir}")

    if args.wandb:
        import wandb
        wandb.log(results)
        wandb.finish()


if __name__ == "__main__":
    main()
