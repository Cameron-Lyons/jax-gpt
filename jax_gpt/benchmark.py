"""
Benchmark the forward pass and training step of JAX GPT-2 models.
Reports latency, throughput, device memory use and model FLOPs utilization (MFU).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import jit, random, value_and_grad

from .data import resolve_train_data_path
from .model import GPT, GPTConfig
from .utils import (
    DEFAULT_BENCHMARK_PEAK_FLOPS,
    DEFAULT_GPT2_BLOCK_SIZE,
    DEFAULT_GPT2_VOCAB_SIZE,
    get_gpt2_model_spec,
    resolve_jax_device,
    sample_language_model_batch,
)


@dataclass
class BenchmarkConfig:
    """Configuration for benchmarking runs."""

    model_size: Literal["124M", "355M", "774M", "1558M"] = "124M"
    batch_size: int = 8
    block_size: int = DEFAULT_GPT2_BLOCK_SIZE
    vocab_size: int = DEFAULT_GPT2_VOCAB_SIZE

    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 10
    benchmark_steps: int = 50

    device: Literal["cpu", "gpu", "tpu"] = "gpu"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    compile: bool = True
    profile: bool = False

    use_real_data: bool = True
    data_dir: str = "data"
    dataset: str = "openwebtext"

    measure_memory: bool = True
    measure_throughput: bool = True
    measure_latency: bool = True
    measure_mfu: bool = True
    num_runs: int = 3
    peak_flops: Optional[float] = None

    output_dir: str = "benchmarks"
    save_results: bool = True
    verbose: bool = True


class BenchmarkRunner:
    """Build a GPT-2 model and time its forward pass and training step."""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.results: Dict[str, Any] = {}

        self.setup_device()

        self.setup_model()
        self.setup_data()
        self.setup_optimizer()

        if self.config.save_results:
            self.output_dir = Path(self.config.output_dir)
            self.output_dir.mkdir(exist_ok=True)

    def setup_device(self):
        """Select the JAX device and compute dtype."""
        self.device = resolve_jax_device(self.config.device)
        self.config.device = self.device.platform
        print(f"Using device: {self.device}")

        self.dtype = getattr(jnp, self.config.dtype)
        print(f"Using dtype: {self.config.dtype}")

    def setup_model(self):
        """Initialize the GPT-2 model."""
        hparams = get_gpt2_model_spec(self.config.model_size)

        self.model_config = GPTConfig(
            n_layer=hparams["n_layer"],
            n_head=hparams["n_head"],
            n_embd=hparams["n_embd"],
            vocab_size=self.config.vocab_size,
            block_size=self.config.block_size,
            embd_pdrop=0.0,
            resid_pdrop=0.0,
            attn_pdrop=0.0,
            bias=True,
            dtype=self.config.dtype,
        )

        self.model = GPT(self.model_config)

        self.rng = random.PRNGKey(0)
        self.rng, init_rng = random.split(self.rng)

        dummy_input = jnp.ones((1, self.config.block_size), dtype=jnp.int32)
        self.variables = self.model.init(init_rng, dummy_input)

        print(f"Model initialized: {self.config.model_size}")
        print(f"Parameters: {self.count_parameters():,}")

    def setup_data(self):
        """Load real token data or generate synthetic tokens."""
        if self.config.use_real_data:
            self.setup_real_data()
        else:
            self.setup_synthetic_data()

    def setup_real_data(self):
        """Memory-map the training split, or use synthetic data if it is missing."""
        train_path = resolve_train_data_path(self.config.data_dir, self.config.dataset)
        if train_path is not None:
            self.train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
            print(f"Loaded real data: {len(self.train_data):,} tokens from {train_path}")
            return

        print("Warning: Real data not found, falling back to synthetic data")
        self.config.use_real_data = False
        self.setup_synthetic_data()

    def setup_synthetic_data(self):
        """Generate one million random tokens."""
        self.rng, data_rng = random.split(self.rng)

        self.train_data = random.randint(
            data_rng, shape=(1000000,), minval=0, maxval=self.config.vocab_size, dtype=jnp.uint16
        )
        print("Using synthetic data for benchmarking")

    def setup_optimizer(self):
        """Create the AdamW optimizer and the training step."""
        self.optimizer = optax.adamw(
            learning_rate=self.config.learning_rate, weight_decay=self.config.weight_decay
        )

        self.opt_state = self.optimizer.init(self.variables["params"])

        self.create_training_step()

    def create_training_step(self):
        """Create the training step, JIT-compiled when `compile` is set."""

        def loss_fn(params, batch):
            x, y = batch
            logits, loss, _ = cast(
                tuple[jax.Array, jax.Array, Any],
                self.model.apply({"params": params}, x, targets=y, training=True),
            )
            return loss, logits

        def train_step(params, opt_state, batch):
            (loss, logits), grads = value_and_grad(loss_fn, has_aux=True)(params, batch)
            updates, new_opt_state = self.optimizer.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            return new_params, new_opt_state, loss

        if self.config.compile:
            self.train_step = jit(train_step)
        else:
            self.train_step = train_step

    def get_batch(self) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Get a random batch of data."""
        self.rng, batch_rng = random.split(self.rng)
        return sample_language_model_batch(
            self.train_data,
            batch_size=self.config.batch_size,
            block_size=self.config.block_size,
            rng=batch_rng,
        )

    def count_parameters(self) -> int:
        """Count model parameters."""
        return sum(leaf.size for leaf in jax.tree_util.tree_leaves(self.variables["params"]))

    @contextmanager
    def measure_time(self, name: str):
        """Record wall-clock time and memory change for the enclosed block."""
        start_time = time.time()
        start_memory = self.get_memory_usage() if self.config.measure_memory else None

        yield

        end_time = time.time()
        end_memory = self.get_memory_usage() if self.config.measure_memory else None

        duration = end_time - start_time
        memory_used = (
            end_memory - start_memory
            if start_memory is not None and end_memory is not None
            else None
        )

        self.results[f"{name}_time"] = duration
        if memory_used is not None:
            self.results[f"{name}_memory"] = memory_used

        if self.config.verbose:
            print(f"{name}: {duration:.4f}s")
            if memory_used is not None:
                print(f"{name} memory: {memory_used:.2f}MB")

    def get_memory_usage(self) -> Optional[float]:
        """Get current device memory usage in MB, if available."""
        try:
            stats = jax.devices()[0].memory_stats()
            if stats is not None:
                return float(stats.get("bytes_in_use", 0)) / 1024 / 1024
        except Exception:
            pass
        return None

    def benchmark_forward_pass(self) -> Dict[str, Any]:
        """Time forward passes and report latency and throughput."""
        print("\n=== Forward Pass Benchmark ===")

        latencies = []
        throughputs = []

        for run in range(self.config.num_runs):
            for _ in range(self.config.warmup_steps):
                batch = self.get_batch()
                out = self.model.apply({"params": self.variables["params"]}, batch[0])
                jax.block_until_ready(out)

            with self.measure_time(f"forward_pass_run_{run}"):
                for _ in range(self.config.benchmark_steps):
                    batch = self.get_batch()
                    start_time = time.time()
                    out = self.model.apply({"params": self.variables["params"]}, batch[0])
                    jax.block_until_ready(out)
                    end_time = time.time()

                    latency = (end_time - start_time) * 1000
                    throughput = self.config.batch_size / (end_time - start_time)

                    latencies.append(latency)
                    throughputs.append(throughput)

        results = {
            "latency_ms": {
                "mean": statistics.mean(latencies),
                "median": statistics.median(latencies),
                "std": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                "min": min(latencies),
                "max": max(latencies),
            },
            "throughput_samples_per_sec": {
                "mean": statistics.mean(throughputs),
                "median": statistics.median(throughputs),
                "std": statistics.stdev(throughputs) if len(throughputs) > 1 else 0,
                "min": min(throughputs),
                "max": max(throughputs),
            },
        }

        if self.config.verbose:
            print(
                f"Latency: {results['latency_ms']['mean']:.2f}"
                f" ± {results['latency_ms']['std']:.2f} ms"
            )
            print(f"Throughput: {results['throughput_samples_per_sec']['mean']:.2f} samples/sec")

        return results

    def benchmark_training_step(self) -> Dict[str, Any]:
        """Time training steps and report latency and throughput."""
        print("\n=== Training Step Benchmark ===")

        latencies = []
        throughputs = []

        params = self.variables["params"]
        opt_state = self.opt_state

        for run in range(self.config.num_runs):
            for _ in range(self.config.warmup_steps):
                batch = self.get_batch()
                params, opt_state, loss = self.train_step(params, opt_state, batch)
                jax.block_until_ready(loss)

            with self.measure_time(f"training_step_run_{run}"):
                for _ in range(self.config.benchmark_steps):
                    batch = self.get_batch()
                    start_time = time.time()
                    params, opt_state, loss = self.train_step(params, opt_state, batch)
                    jax.block_until_ready(loss)
                    end_time = time.time()

                    latency = (end_time - start_time) * 1000
                    throughput = self.config.batch_size / (end_time - start_time)

                    latencies.append(latency)
                    throughputs.append(throughput)

        results = {
            "latency_ms": {
                "mean": statistics.mean(latencies),
                "median": statistics.median(latencies),
                "std": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                "min": min(latencies),
                "max": max(latencies),
            },
            "throughput_samples_per_sec": {
                "mean": statistics.mean(throughputs),
                "median": statistics.median(throughputs),
                "std": statistics.stdev(throughputs) if len(throughputs) > 1 else 0,
                "min": min(throughputs),
                "max": max(throughputs),
            },
        }

        if self.config.verbose:
            print(
                f"Latency: {results['latency_ms']['mean']:.2f}"
                f" ± {results['latency_ms']['std']:.2f} ms"
            )
            print(f"Throughput: {results['throughput_samples_per_sec']['mean']:.2f} samples/sec")

        return results

    def benchmark_memory_usage(self) -> Dict[str, Any]:
        """Measure device memory before and after each forward pass."""
        if not self.config.measure_memory:
            return {}

        print("\n=== Memory Usage Benchmark ===")

        memory_usage = []

        baseline_memory = self.get_memory_usage()

        for _ in range(self.config.benchmark_steps):
            batch = self.get_batch()
            current_memory = self.get_memory_usage()
            out = self.model.apply({"params": self.variables["params"]}, batch[0])
            jax.block_until_ready(out)
            peak_memory = self.get_memory_usage()

            memory_usage.append(
                {
                    "baseline": baseline_memory,
                    "current": current_memory,
                    "peak": peak_memory,
                    "delta": peak_memory - current_memory if current_memory and peak_memory else 0,
                }
            )

        deltas = [m["delta"] for m in memory_usage if m["delta"] is not None]

        results = {
            "baseline_memory_mb": baseline_memory,
            "peak_memory_mb": max(m["peak"] for m in memory_usage if m["peak"]),
            "memory_delta_mb": {
                "mean": statistics.mean(deltas) if deltas else 0,
                "median": statistics.median(deltas) if deltas else 0,
                "std": statistics.stdev(deltas) if len(deltas) > 1 else 0,
                "max": max(deltas) if deltas else 0,
            },
        }

        if self.config.verbose:
            baseline = results["baseline_memory_mb"]
            peak = results["peak_memory_mb"]
            delta = results["memory_delta_mb"]
            if baseline is not None:
                print(f"Baseline memory: {baseline:.2f} MB")
            if peak is not None:
                print(f"Peak memory: {peak:.2f} MB")
            assert isinstance(delta, dict)
            print(f"Memory delta: {delta['mean']:.2f} ± {delta['std']:.2f} MB")

        return results

    def calculate_mfu(self, throughput: float, forward_only: bool = False) -> float:
        """Calculate Model FLOPs Utilization (MFU).

        Uses the standard approximation: 6*N FLOPs per token for a training
        step (2*N forward + 4*N backward), or 2*N for forward-only inference.
        """
        n_params = self.count_parameters()
        seq_length = self.config.block_size
        flops_per_token = 2 * n_params if forward_only else 6 * n_params
        tokens_per_sec = throughput * seq_length
        actual_flops = flops_per_token * tokens_per_sec

        if self.config.peak_flops is not None:
            peak_flops = self.config.peak_flops
        else:
            peak_flops = DEFAULT_BENCHMARK_PEAK_FLOPS

        return actual_flops / peak_flops

    def run_comprehensive_benchmark(self) -> Dict[str, Any]:
        """Run every benchmark, compute MFU, and save the results if configured."""
        print(f"\n{'=' * 60}")
        print(f"Benchmark: {self.config.model_size}")
        print(f"Batch size: {self.config.batch_size}, Block size: {self.config.block_size}")
        print(f"Device: {self.config.device}, Dtype: {self.config.dtype}")
        print(f"Compile: {self.config.compile}")
        print(f"{'=' * 60}")

        forward_results = self.benchmark_forward_pass()
        training_results = self.benchmark_training_step()
        memory_results = self.benchmark_memory_usage()

        if self.config.measure_mfu:
            forward_mfu = self.calculate_mfu(
                forward_results["throughput_samples_per_sec"]["mean"],
                forward_only=True,
            )
            training_mfu = self.calculate_mfu(
                training_results["throughput_samples_per_sec"]["mean"],
                forward_only=False,
            )

            mfu_results = {"forward_mfu": forward_mfu, "training_mfu": training_mfu}

            if self.config.verbose:
                print("\nModel FLOPs Utilization (MFU):")
                print(f"Forward pass: {forward_mfu * 100:.2f}%")
                print(f"Training step: {training_mfu * 100:.2f}%")
        else:
            mfu_results = {}

        self.results = {
            "config": self.config.__dict__,
            "model_info": {
                "model_size": self.config.model_size,
                "parameters": self.count_parameters(),
                "parameters_mb": self.count_parameters() * 4 / (1024 * 1024),
            },
            "forward_pass": forward_results,
            "training_step": training_results,
            "memory_usage": memory_results,
            "mfu": mfu_results,
            "timestamp": time.time(),
        }

        if self.config.save_results:
            self.save_results()

        return self.results

    def save_results(self):
        """Save benchmark results to file."""
        timestamp = int(time.time())
        filename = f"benchmark_{self.config.model_size}_{timestamp}.json"
        filepath = self.output_dir / filename

        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=2)

        print(f"\nResults saved to: {filepath}")


def main():
    """Parse command-line arguments and run the benchmarks."""
    parser = argparse.ArgumentParser(description="Benchmark JAX GPT-2 models")

    parser.add_argument(
        "--model_size",
        type=str,
        default="124M",
        choices=["124M", "355M", "774M", "1558M"],
        help="GPT-2 model size",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for benchmarking")
    parser.add_argument(
        "--block_size",
        type=int,
        default=DEFAULT_GPT2_BLOCK_SIZE,
        help="Sequence length for benchmarking",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        choices=["cpu", "gpu", "tpu"],
        help="Device to run benchmarks on",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Data type for computation",
    )
    parser.add_argument("--compile", action="store_true", default=True, help="Use JIT compilation")
    parser.add_argument(
        "--no_compile", dest="compile", action="store_false", help="Disable JIT compilation"
    )

    parser.add_argument("--warmup_steps", type=int, default=10, help="Number of warmup steps")
    parser.add_argument("--benchmark_steps", type=int, default=50, help="Number of benchmark steps")
    parser.add_argument("--num_runs", type=int, default=3, help="Number of benchmark runs")

    parser.add_argument(
        "--peak_flops",
        type=float,
        default=None,
        help=(
            "Peak device FLOPS for MFU calculation "
            f"(default: {DEFAULT_BENCHMARK_PEAK_FLOPS:.0e} for A100 BF16)"
        ),
    )

    parser.add_argument(
        "--use_real_data", action="store_true", default=True, help="Use real data for benchmarking"
    )
    parser.add_argument(
        "--use_synthetic_data",
        dest="use_real_data",
        action="store_false",
        help="Use synthetic data for benchmarking",
    )
    parser.add_argument(
        "--data_dir", type=str, default="data", help="Directory containing training data"
    )

    parser.add_argument(
        "--output_dir", type=str, default="benchmarks", help="Directory to save benchmark results"
    )
    parser.add_argument(
        "--no_save", dest="save_results", action="store_false", help="Don't save benchmark results"
    )
    parser.add_argument("--verbose", action="store_true", default=True, help="Verbose output")
    parser.add_argument("--quiet", dest="verbose", action="store_false", help="Quiet output")

    args = parser.parse_args()

    config = BenchmarkConfig(
        model_size=args.model_size,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=args.device,
        dtype=args.dtype,
        compile=args.compile,
        warmup_steps=args.warmup_steps,
        benchmark_steps=args.benchmark_steps,
        num_runs=args.num_runs,
        peak_flops=args.peak_flops,
        use_real_data=args.use_real_data,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        save_results=args.save_results,
        verbose=args.verbose,
    )

    runner = BenchmarkRunner(config)
    results = runner.run_comprehensive_benchmark()

    if config.verbose:
        print(f"\n{'=' * 60}")
        print("BENCHMARK SUMMARY")
        print(f"{'=' * 60}")
        print(f"Model: {config.model_size}")
        print(f"Parameters: {results['model_info']['parameters']:,}")
        print(f"Forward latency: {results['forward_pass']['latency_ms']['mean']:.2f} ms")
        print(f"Training latency: {results['training_step']['latency_ms']['mean']:.2f} ms")
        fwd_tp = results["forward_pass"]["throughput_samples_per_sec"]["mean"]
        train_tp = results["training_step"]["throughput_samples_per_sec"]["mean"]
        print(f"Forward throughput: {fwd_tp:.2f} samples/sec")
        print(f"Training throughput: {train_tp:.2f} samples/sec")

        if "mfu" in results and results["mfu"]:
            print(f"Forward MFU: {results['mfu']['forward_mfu'] * 100:.2f}%")
            print(f"Training MFU: {results['mfu']['training_mfu'] * 100:.2f}%")


if __name__ == "__main__":
    main()
