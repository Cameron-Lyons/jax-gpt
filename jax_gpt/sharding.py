"""SPMD data-parallel sharding helpers for JAX GPT-2 training.

Uses `NamedSharding` and `PartitionSpec` from `jax.sharding`. Data is split
along the batch dimension across all devices, and every device holds a full
copy of the parameters.

With one device, the mesh has a single entry and nothing is split.
"""

from typing import Any, Dict, cast

import jax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


def create_mesh(axis_name: str = "data") -> Mesh:
    """Create a 1-D device mesh for data parallelism."""
    devices = jax.devices()
    return Mesh(devices, axis_names=(axis_name,))


def data_sharding(mesh: Mesh, axis_name: str = "data") -> NamedSharding:
    """Shard data tensors along the batch dimension and replicate the sequence dimension."""
    return NamedSharding(mesh, P(axis_name, None))


def replicated_sharding(mesh: Mesh) -> NamedSharding:
    """Sharding that copies a tensor, such as a parameter, to every device."""
    return NamedSharding(mesh, P())


def shard_params(params: Dict[str, Any], mesh: Mesh) -> Dict[str, Any]:
    """Replicate parameters across all devices."""
    rep = replicated_sharding(mesh)
    return cast(Dict[str, Any], jax.tree.map(lambda x: jax.device_put(x, rep), params))


def shard_batch(
    batch: tuple[jax.Array, ...], mesh: Mesh, axis_name: str = "data"
) -> tuple[jax.Array, ...]:
    """Shard an (x, y) batch along the batch dimension."""
    ds = data_sharding(mesh, axis_name)
    return tuple(jax.device_put(x, ds) for x in batch)


def get_num_devices() -> int:
    """Return the number of available JAX devices."""
    return int(jax.device_count())
