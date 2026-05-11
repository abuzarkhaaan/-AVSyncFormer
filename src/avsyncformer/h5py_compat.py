from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Iterator

import numpy as np


class Dataset:
    def __init__(self, value: Any) -> None:
        self._value = value

    def __getitem__(self, item: Any) -> Any:
        if item == ():
            return self._value
        raise KeyError(item)


class Group:
    def __init__(self, backing: dict[str, Any]) -> None:
        self._backing = backing

    def create_group(self, name: str) -> "Group":
        group = {}
        self._backing[name] = group
        return Group(group)

    def require_group(self, name: str) -> "Group":
        value = self._backing.get(name)
        if isinstance(value, dict):
            return Group(value)
        if value is None:
            return self.create_group(name)
        raise TypeError(f"{name} already exists as a dataset")

    def create_dataset(self, name: str, data: Any) -> Dataset:
        value = np.asarray(data) if not isinstance(data, (bytes, np.bytes_)) else data
        self._backing[name] = value
        return Dataset(value)

    def items(self) -> Iterator[tuple[str, "Group | Dataset"]]:
        for key, value in self._backing.items():
            if isinstance(value, dict):
                yield key, Group(value)
            else:
                yield key, Dataset(value)

    def __contains__(self, item: str) -> bool:
        return item in self._backing

    def __getitem__(self, item: str) -> "Group | Dataset":
        value = self._backing[item]
        if isinstance(value, dict):
            return Group(value)
        return Dataset(value)


class File(Group):
    def __init__(self, path: str | Path, mode: str = "r") -> None:
        self.path = Path(path)
        self.mode = mode
        if mode in {"r", "r+"}:
            with self.path.open("rb") as handle:
                backing = pickle.load(handle)
        else:
            backing = {}
        super().__init__(backing)

    def __enter__(self) -> "File":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is None and self.mode in {"w", "a", "r+"}:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("wb") as handle:
                pickle.dump(self._backing, handle)

