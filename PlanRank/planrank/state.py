from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Operation(str, Enum):
    RETRIEVE = 'retrieve'
    FILTER = 'filter'
    RANK = 'rank'
    EXPOSE = 'expose'
    TERMINATE = 'terminate'


class Instruction(str, Enum):
    INSERT = 'insert'
    BRANCH = 'branch'
    MERGE = 'merge'
    REPAIR = 'repair'
    COMMIT = 'commit'


DETERMINISTIC = frozenset({Operation.RETRIEVE, Operation.FILTER, Operation.RANK})
RESOURCE_NAMES = ('retrieval', 'ranking', 'editing', 'interaction')


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class Resources:
    values: tuple[float, float, float, float]

    def __post_init__(self):
        if len(self.values) != 4 or any(not math.isfinite(x) or x < 0 for x in self.values):
            raise ValueError('Invalid resource vector')

    @classmethod
    def from_mapping(cls, mapping):
        if set(mapping) != set(RESOURCE_NAMES):
            raise ValueError('Resource names must match ' + str(RESOURCE_NAMES))
        return cls(tuple(float(mapping[k]) for k in RESOURCE_NAMES))

    @classmethod
    def zero(cls):
        return cls((0., 0., 0., 0.))

    def allows(self, cost):
        return all(a + 1e-9 >= b for a, b in zip(self.values, cost.values))

    def spend(self, cost):
        if not self.allows(cost):
            raise ValueError('Resource budget exceeded')
        return Resources(tuple(max(0., a - b) for a, b in zip(self.values, cost.values)))

    def normalized(self, scales):
        return sum(a / b for a, b in zip(self.values, scales.values))


@dataclass(frozen=True)
class OperationSpec:
    operation: Operation
    name: str
    parameters: str = '{}'
    external_keys: tuple[str, ...] = ()
    input_kinds: tuple[str, ...] = ()
    min_inputs: int = 0
    max_inputs: int = 0

    def __post_init__(self):
        if self.min_inputs < 0 or self.max_inputs < self.min_inputs:
            raise ValueError('Invalid operation arity')
        if not isinstance(self.operation, Operation) or not self.name:
            raise ValueError('Invalid operation label')
        if not isinstance(json.loads(self.parameters), dict):
            raise ValueError('Parameters must be a JSON object')
        if self.operation == Operation.RETRIEVE and self.max_inputs != 0:
            raise ValueError('Retrieval has no data predecessors')
        if self.operation in (Operation.FILTER, Operation.RANK, Operation.EXPOSE) and self.min_inputs < 1:
            raise ValueError('Operation requires collection input')
        if self.operation in (Operation.FILTER, Operation.RANK, Operation.EXPOSE) and set(self.input_kinds) != {'collection'}:
            raise ValueError('Operation consumes collections')
        object.__setattr__(self, 'parameters', canonical(json.loads(self.parameters)))
        object.__setattr__(self, 'external_keys', tuple(sorted(set(self.external_keys))))

    @classmethod
    def make(cls, operation, name, parameters=None, external_keys=(), input_kinds=None, min_inputs=None, max_inputs=None):
        operation = Operation(operation)
        collection = operation in (Operation.FILTER, Operation.RANK, Operation.EXPOSE)
        kinds = ('collection',) if collection else (('collection', 'observation') if operation == Operation.TERMINATE else ())
        return cls(operation, name, canonical(parameters or {}), tuple(external_keys), tuple(kinds if input_kinds is None else input_kinds),
                   int(collection) if min_inputs is None else min_inputs, int(collection) if max_inputs is None else max_inputs)

    @property
    def output_kind(self):
        return 'collection' if self.operation in DETERMINISTIC else ('observation' if self.operation == Operation.EXPOSE else 'terminal')

    @property
    def label(self):
        return (self.operation.value, self.name, self.parameters)


@dataclass(frozen=True, order=True)
class Predicate:
    path: tuple[str, ...]
    operator: str
    operand: str = 'null'

    @classmethod
    def make(cls, path, operator, operand=None):
        if operator not in {'eq', 'ne', 'lt', 'le', 'gt', 'ge', 'in', 'contains', 'exists'}:
            raise ValueError('Unknown predicate operator')
        return cls(tuple(path), operator, canonical(operand))

    def matches(self, value):
        try:
            for part in self.path:
                value = value[int(part)] if isinstance(value, (tuple, list)) else value[part]
        except (KeyError, IndexError, TypeError, ValueError):
            return False
        target = json.loads(self.operand)
        try:
            match self.operator:
                case 'eq': return value == target
                case 'ne': return value != target
                case 'lt': return value < target
                case 'le': return value <= target
                case 'gt': return value > target
                case 'ge': return value >= target
                case 'in': return value in target
                case 'contains': return target in value
                case 'exists': return True
        except (TypeError, ValueError):
            return False
        raise ValueError('Unknown predicate operator')


@dataclass(frozen=True, order=True)
class Condition:
    source: int
    predicate: Predicate


Guard = tuple[tuple[Condition, ...], ...]
UNCONDITIONAL: Guard = ((),)


def normalize_guard(clauses):
    unique = {tuple(sorted(set(c))) for c in clauses}
    return tuple(sorted(c for c in unique if not any(set(other) < set(c) for other in unique)))


def and_guard(left, right):
    return normalize_guard(a + b for a in left for b in right)


@dataclass(frozen=True)
class Vertex:
    id: int
    spec: OperationSpec
    parents: tuple[int, ...] = ()
    guard: Guard = UNCONDITIONAL

    @property
    def sources(self):
        return frozenset(c.source for clause in self.guard for c in clause)


@dataclass
class ASPG:
    vertices: dict[int, Vertex] = field(default_factory=dict)
    next_id: int = 0

    def topological(self):
        pending = {i: set(v.parents) | set(v.sources) for i, v in self.vertices.items()}
        if any(not deps <= self.vertices.keys() for deps in pending.values()):
            raise ValueError('Missing dependency')
        order = []
        while pending:
            ready = sorted(i for i, deps in pending.items() if not deps)
            if not ready:
                raise ValueError('ASPG must be acyclic')
            for i in ready:
                del pending[i]
            for deps in pending.values():
                deps.difference_update(ready)
            order.extend(ready)
        return order

    def validate(self):
        self.topological()
        for i, vertex in self.vertices.items():
            if vertex.id != i or not vertex.guard or len(set(vertex.parents)) != len(vertex.parents):
                raise ValueError('Invalid vertex')
            spec = vertex.spec
            if not spec.min_inputs <= len(vertex.parents) <= spec.max_inputs:
                raise ValueError('Invalid data arity')
            if any(self.vertices[p].spec.output_kind not in spec.input_kinds for p in vertex.parents):
                raise ValueError('Incompatible data dependency')
            if any(self.vertices[p].spec.operation != Operation.EXPOSE for p in vertex.sources):
                raise ValueError('Conditional sources must be immutable exposure observations')

    def frontier(self, ledger):
        done = ledger.completed.keys()
        return tuple(i for i in self.topological() if i not in done and set(self.vertices[i].parents) <= done and
                     any(all(c.source in done and c.predicate.matches(ledger.completed[c.source].output) for c in clause)
                         for clause in self.vertices[i].guard))

    def descendants(self, roots, mutable_only=False):
        found = set(roots)
        for i in self.topological():
            v = self.vertices[i]
            if set(v.parents) & found and (not mutable_only or v.spec.operation in DETERMINISTIC):
                found.add(i)
        return found


@dataclass(frozen=True)
class Record:
    signature: tuple
    versions: tuple
    payload: str
    observation_id: int | None = None

    @property
    def output(self):
        return json.loads(self.payload)


@dataclass
class Ledger:
    completed: dict[int, Record] = field(default_factory=dict)
    cache: dict[tuple, Record] = field(default_factory=dict)
    observations: dict[int, Record] = field(default_factory=dict)
    next_observation_id: int = 0
    cache_hits: int = 0
    executions: int = 0


@dataclass
class SearchState:
    query: str
    budget: Resources
    initial_budget: Resources
    history: tuple[int, ...] = ()
    candidates: Any = None
    progress: float = 0.
    external: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, int] = field(default_factory=dict)
    graph: ASPG = field(default_factory=ASPG)
    ledger: Ledger = field(default_factory=Ledger)
    phase: str = 'edit'
    depth: int = 0
    terminal: bool = False
    success: bool = False
    reason: str = ''
    operation_calls: int = 0
    operation_limit: int = 100
    tool_budget: float | None = None

    def clone(self):
        return copy.deepcopy(self)

    def input_versions(self, spec):
        return tuple((k, self.versions.get(k, 0)) for k in spec.external_keys)

    def signature(self, vertex_id, structural=False):
        vertex = self.graph.vertices[vertex_id]
        if vertex.spec.operation not in DETERMINISTIC:
            record = self.ledger.completed.get(vertex_id)
            return record.signature if record is not None else ('pending_observation', vertex_id)
        parents = tuple(self.signature(p, structural=True) if structural else self.ledger.completed[p].signature for p in vertex.parents)
        return (vertex.spec.label, parents, self.input_versions(vertex.spec))

    def update_external(self, updates, changed_keys=()):
        changed = set(changed_keys)
        for key, value in updates.items():
            if key not in self.external or canonical(self.external[key]) != canonical(value):
                changed.add(key)
            self.external[key] = copy.deepcopy(value)
            if key == 'candidate_index':
                self.candidates = copy.deepcopy(value)
        for key in changed:
            self.versions[key] = self.versions.get(key, 0) + 1
        return changed

    def invalidate(self):
        direct = {i for i, rec in self.ledger.completed.items()
                  if self.graph.vertices[i].spec.operation in DETERMINISTIC and rec.versions != self.input_versions(self.graph.vertices[i].spec)}
        affected = self.graph.descendants(direct, mutable_only=True)
        for i in affected:
            self.ledger.completed.pop(i, None)
        def current(signature):
            if len(signature) != 3:
                return True
            _, parents, versions = signature
            return all(self.versions.get(key, 0) == version for key, version in versions) and all(current(p) for p in parents)
        self.ledger.cache = {key: record for key, record in self.ledger.cache.items() if current(key)}
        return affected


@dataclass(frozen=True)
class EditAction:
    instruction: Instruction
    spec: OperationSpec | None = None
    parents: tuple[int, ...] = ()
    guard: Guard = UNCONDITIONAL
    target: int | None = None
    other: int | None = None
    delete: bool = False

    def referenced_vertices(self):
        return tuple(dict.fromkeys(self.parents + tuple(c.source for clause in self.guard for c in clause) +
                                  tuple(i for i in (self.target, self.other) if i is not None)))
