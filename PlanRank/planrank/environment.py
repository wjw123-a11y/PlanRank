from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .state import OperationSpec, Predicate, Resources, SearchState, Vertex


@dataclass
class InitialContext:
    external: dict[str, Any] = field(default_factory=dict)
    candidates: Any = None
    progress: float = 0.


@dataclass
class ExecutionOutcome:
    output: Any
    progress: float | None = None
    relevance: float = 0.
    success: bool = False
    terminal: bool = False
    external_updates: dict[str, Any] = field(default_factory=dict)
    changed_keys: tuple[str, ...] = ()
    needs_adaptation: bool = False
    candidates: Any = None


class SearchEnvironment(ABC):
    def initialize(self, query: str) -> InitialContext:
        return InitialContext()

    @abstractmethod
    def operations(self, state: SearchState) -> tuple[OperationSpec, ...]:
        raise NotImplementedError

    @abstractmethod
    def predicates(self, state: SearchState) -> tuple[Predicate, ...]:
        raise NotImplementedError

    def available(self, state: SearchState, spec: OperationSpec) -> bool:
        return True

    @abstractmethod
    def cost(self, state: SearchState, spec: OperationSpec) -> Resources:
        raise NotImplementedError

    @abstractmethod
    def execute(self, state: SearchState, vertex: Vertex, inputs: tuple[Any, ...]) -> ExecutionOutcome:
        raise NotImplementedError
