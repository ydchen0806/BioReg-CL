"""Factory for building CL benchmarks."""

from .split_cifar import SplitCIFAR100, SplitCIFAR10


BENCHMARK_REGISTRY = {
    "split_cifar100": SplitCIFAR100,
    "split_cifar10": SplitCIFAR10,
}


def build_benchmark(config: dict):
    name = config["name"].lower()
    if name not in BENCHMARK_REGISTRY:
        raise ValueError(
            f"Unknown benchmark '{name}'. Available: {list(BENCHMARK_REGISTRY.keys())}"
        )
    cls = BENCHMARK_REGISTRY[name]
    return cls(**{k: v for k, v in config.items() if k != "name"})
