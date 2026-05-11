from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

try:
    import h5py
except ModuleNotFoundError:
    from avsyncformer import h5py_compat as h5py


def _ensure_parent(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def save_npy(path: str | Path, array: np.ndarray) -> Path:
    target = _ensure_parent(path)
    np.save(target, np.asarray(array))
    return target


def load_npy(path: str | Path) -> np.ndarray:
    return np.load(Path(path), allow_pickle=False)


def save_npz(path: str | Path, **arrays: Any) -> Path:
    target = _ensure_parent(path)
    normalized = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.kind in {"U", "O"}:
            normalized[key] = array.astype("U")
        else:
            normalized[key] = array
    np.savez(target, **normalized)
    return target


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _write_h5_group(group: h5py.Group, payload: Mapping[str, Any]) -> None:
    for key, value in payload.items():
        if isinstance(value, Mapping):
            _write_h5_group(group.create_group(str(key)), value)
        else:
            array = np.asarray(value)
            if isinstance(value, str):
                group.create_dataset(str(key), data=np.bytes_(value))
            elif array.dtype.kind in {"U", "O"}:
                group.create_dataset(str(key), data=array.astype("S"))
            else:
                group.create_dataset(str(key), data=array)


def save_h5(path: str | Path, payload: Mapping[str, Any]) -> Path:
    target = _ensure_parent(path)
    with h5py.File(target, "w") as handle:
        _write_h5_group(handle, payload)
    return target


def _read_h5_group(group: h5py.Group) -> dict[str, Any]:
    content: dict[str, Any] = {}
    for key, value in group.items():
        if isinstance(value, h5py.Group):
            content[key] = _read_h5_group(value)
        else:
            loaded = value[()]
            if isinstance(loaded, bytes):
                content[key] = loaded.decode("utf-8")
            elif isinstance(loaded, np.ndarray) and loaded.dtype.kind == "S":
                content[key] = loaded.astype("U")
            else:
                content[key] = loaded
    return content


def load_h5(path: str | Path) -> dict[str, Any]:
    with h5py.File(Path(path), "r") as handle:
        return _read_h5_group(handle)


def save_torch(path: str | Path, payload: Any) -> Path:
    target = _ensure_parent(path)
    torch.save(payload, target)
    return target


def load_torch(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


def save_json(path: str | Path, payload: Any) -> Path:
    target = _ensure_parent(path)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return target


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_csv(path: str | Path, payload: pd.DataFrame | list[dict[str, Any]] | dict[str, list[Any]]) -> Path:
    target = _ensure_parent(path)
    frame = payload if isinstance(payload, pd.DataFrame) else pd.DataFrame(payload)
    frame.to_csv(target, index=False)
    return target


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path))


def sqlite_connection(path: str | Path) -> sqlite3.Connection:
    target = _ensure_parent(path)
    return sqlite3.connect(target)


def initialize_sqlite_database(path: str | Path, schema: str | list[str]) -> Path:
    statements = [schema] if isinstance(schema, str) else schema
    with sqlite_connection(path) as connection:
        cursor = connection.cursor()
        for statement in statements:
            cursor.executescript(statement)
        connection.commit()
    return Path(path)


def write_dataframe_to_sqlite(path: str | Path, table_name: str, frame: pd.DataFrame, if_exists: str = "replace") -> Path:
    with sqlite_connection(path) as connection:
        frame.to_sql(table_name, connection, if_exists=if_exists, index=False)
        connection.commit()
    return Path(path)


def read_sqlite_table(path: str | Path, table_name: str) -> pd.DataFrame:
    with sqlite_connection(path) as connection:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", connection)


def execute_sqlite_query(path: str | Path, query: str, params: tuple[Any, ...] | None = None) -> pd.DataFrame:
    with sqlite_connection(path) as connection:
        return pd.read_sql_query(query, connection, params=tuple() if params is None else params)


def save_by_suffix(path: str | Path, payload: Any) -> Path:
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        return save_npy(path, payload)
    if suffix == ".npz":
        return save_npz(path, **payload)
    if suffix in {".h5", ".hdf5"}:
        return save_h5(path, payload)
    if suffix == ".pt":
        return save_torch(path, payload)
    if suffix == ".json":
        return save_json(path, payload)
    if suffix == ".csv":
        return save_csv(path, payload)
    if suffix in {".sqlite", ".db"}:
        frame = payload if isinstance(payload, pd.DataFrame) else pd.DataFrame(payload)
        return write_dataframe_to_sqlite(path, "records", frame)
    raise ValueError(f"Unsupported suffix: {suffix}")


def load_by_suffix(path: str | Path) -> Any:
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        return load_npy(path)
    if suffix == ".npz":
        return load_npz(path)
    if suffix in {".h5", ".hdf5"}:
        return load_h5(path)
    if suffix == ".pt":
        return load_torch(path)
    if suffix == ".json":
        return load_json(path)
    if suffix == ".csv":
        return load_csv(path)
    if suffix in {".sqlite", ".db"}:
        return sqlite_connection(path)
    raise ValueError(f"Unsupported suffix: {suffix}")
