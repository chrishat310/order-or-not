from mvbo.benchmarks.synthetic import BraninWithCategoricals, MixedAckley, StyblinskiTang
from mvbo.benchmarks.engibench_wrapper import EngiBenchObjective
from mvbo.benchmarks.janet_benchmarks import JanetBenchmarkSuite
from mvbo.benchmarks.benchmark_registry import (
    BaseBenchmark,
    Ackley5Mixed,
    CrossedBarrelBenchmark,
    Rosenbrock5Mixed,
    SVMBenchmark,
    XGBoostBenchmark,
    get_benchmark,
    list_available_benchmarks,
)

__all__ = [
    "BraninWithCategoricals",
    "MixedAckley",
    "StyblinskiTang",
    "EngiBenchObjective",
    "JanetBenchmarkSuite",
    "BaseBenchmark",
    "Ackley5Mixed",
    "CrossedBarrelBenchmark",
    "Rosenbrock5Mixed",
    "SVMBenchmark",
    "XGBoostBenchmark",
    "get_benchmark",
    "list_available_benchmarks",
]
