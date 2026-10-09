"""Ringpuffer mit benannten Feldern für Off-Policy-Lernen."""
import numpy as np
import torch


class ReplayBuffer:
    """Speichert die letzten `capacity` Einträge; `sample` zieht gleichverteilt aus dem gefüllten Teil."""

    def __init__(self, capacity: int, fields: dict[str, tuple[int, ...]], seed: int):
        self.capacity = capacity
        self._data = {name: np.zeros((capacity, *shape), dtype=np.float32) for name, shape in fields.items()}
        self._rng = np.random.default_rng(seed)
        self._next = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, **values: np.ndarray | float) -> None:
        if set(values) != set(self._data):
            raise KeyError(f"Felder {sorted(values)} passen nicht zu {sorted(self._data)}")
        checked = {}
        for name, value in values.items():
            array = np.asarray(value, dtype=np.float32)
            if array.shape != self._data[name].shape[1:]:  # sonst broadcastet ein Skalar still in ein Vektorfeld
                raise ValueError(f"Feld {name}: Form {array.shape}, erwartet {self._data[name].shape[1:]}")
            if not np.isfinite(array).all():
                raise ValueError(f"Feld {name} enthält nicht endliche Werte")
            checked[name] = array
        for name, array in checked.items():
            self._data[name][self._next] = array
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        if self._size == 0:
            raise ValueError("Der Puffer ist leer")
        idx = self._rng.integers(0, self._size, size=batch_size)
        return {name: torch.from_numpy(array[idx]) for name, array in self._data.items()}
