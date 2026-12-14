from __future__ import annotations

from dataclasses import replace
from copy import copy
from itertools import permutations

from .state import Condition, DETERMINISTIC, EditAction, Instruction, Operation, Resources, UNCONDITIONAL, Vertex, and_guard, normalize_guard


class GraphEditor:
    def __init__(self, executor, config):
        self.executor = executor
        self.environment = executor.environment
        self.config = config['planning']

    def cost(self, action):
        return Resources((0., 0., float(self.config['edit_costs'][action.instruction.value]), 0.))

    def _parents(self, state, spec, exclude=None):
        ids = [i for i, v in state.graph.vertices.items() if i != exclude and v.spec.output_kind in spec.input_kinds]
        for n in range(spec.min_inputs, min(spec.max_inputs, len(ids)) + 1):
            yield from permutations(ids, n)

    def _mutable(self, state, i):
        return i not in state.ledger.completed

    def _guard(self, state, parents):
        guard = UNCONDITIONAL
        for p in parents:
            guard = and_guard(guard, state.graph.vertices[p].guard)
        return guard

    def _merge(self, state, action):
        a, b = action.target, action.other
        graph = state.graph
        va, vb = graph.vertices[a], graph.vertices[b]
        if a == b or va.spec.operation not in DETERMINISTIC or vb.spec.operation not in DETERMINISTIC:
            raise ValueError('Not mergeable')
        if state.signature(a, True) != state.signature(b, True):
            raise ValueError('Unequal signatures')
        if va.parents != vb.parents:
            if not all(state.signature(x, True) == state.signature(y, True) for x, y in zip(va.parents, vb.parents)):
                raise ValueError('Unequal parent signatures')
            if va.guard != vb.guard or any(graph.vertices[x].guard != graph.vertices[y].guard for x, y in zip(va.parents, vb.parents)):
                raise ValueError('Merge equivalent parents first')
        if b in state.ledger.completed and a not in state.ledger.completed:
            a, b, va, vb = b, a, vb, va
        merged_guard = normalize_guard(va.guard + vb.guard)
        graph.vertices[a] = replace(va, guard=merged_guard)
        for i, v in tuple(graph.vertices.items()):
            if i in (a, b) or not ({a, b} & set(v.parents)):
                continue
            parents = tuple(a if p == b else p for p in v.parents)
            guard = v.guard
            if a in v.parents:
                guard = and_guard(guard, va.guard)
            if b in v.parents:
                guard = and_guard(guard, vb.guard)
            graph.vertices[i] = replace(v, parents=parents, guard=guard)
        if b in state.ledger.completed:
            state.ledger.completed.pop(b)
        del graph.vertices[b]

    def _apply_structure(self, state, action):
        graph = state.graph
        op = action.instruction
        if op in (Instruction.INSERT, Instruction.BRANCH):
            if len(graph.vertices) >= self.config['max_vertices'] or action.spec is None:
                raise ValueError('Invalid insertion')
            i = graph.next_id
            graph.next_id += 1
            graph.vertices[i] = Vertex(i, action.spec, action.parents, action.guard)
        elif op == Instruction.MERGE:
            self._merge(state, action)
        elif op == Instruction.REPAIR:
            i = action.target
            if not self._mutable(state, i):
                raise ValueError('Completed vertex cannot be repaired')
            if action.delete:
                if any(i in v.parents or i in v.sources for v in graph.vertices.values()):
                    raise ValueError('Cannot delete a dependency')
                del graph.vertices[i]
            else:
                graph.vertices[i] = Vertex(i, action.spec, action.parents, action.guard)
        elif op == Instruction.COMMIT:
            state.phase = 'execute'
            state.depth = 0
        else:
            raise ValueError('Unknown instruction')
        graph.validate()

    def apply(self, state, action):
        if state.terminal or state.phase != 'edit' or state.depth >= self.config['max_edit_depth']:
            raise ValueError('Editing unavailable')
        if state.depth == self.config['max_edit_depth'] - 1 and action.instruction != Instruction.COMMIT:
            raise ValueError('Last edit must commit')
        cost = self.cost(action)
        if action.spec is not None and (action.spec not in self.environment.operations(state) or not self.environment.available(state, action.spec)):
            raise ValueError('Unavailable operation configuration')
        result = copy(state)
        result.graph = copy(state.graph)
        result.graph.vertices = state.graph.vertices.copy()
        result.ledger = copy(state.ledger)
        result.ledger.completed = state.ledger.completed.copy()
        result.budget = result.budget.spend(cost)
        before = result.graph.vertices.copy()
        completed_before = result.ledger.completed.copy()
        self._apply_structure(result, action)
        if action.spec is not None:
            signature = result.signature(result.graph.next_id - 1 if action.instruction in (Instruction.INSERT, Instruction.BRANCH) else action.target, True)
            cached = signature in result.ledger.cache
            operation_cost = self.executor.cache_cost if cached else self.environment.cost(result, action.spec)
            if not result.budget.allows(operation_cost) or (result.tool_budget is not None and self.executor.tool_cost(operation_cost) > result.tool_budget + 1e-9):
                raise ValueError('Operation exceeds remaining budget')
            if not cached and result.operation_calls >= result.operation_limit:
                raise ValueError('Search operation limit exhausted')
        for i, record in completed_before.items():
            if i not in result.graph.vertices:
                if action.instruction != Instruction.MERGE or before[i].spec.operation not in DETERMINISTIC:
                    raise ValueError('Lost completed operation')
                continue
            v = result.graph.vertices[i]
            if v.spec != before[i].spec or (v.spec.operation in DETERMINISTIC and result.signature(i, True) != record.signature):
                raise ValueError('Changed valid computation')
        if action.instruction == Instruction.COMMIT:
            if not self.executor.frontier(result):
                raise ValueError('Commit requires feasible continuation')
        else:
            result.depth += 1
            if not result.budget.allows(self.cost(EditAction(Instruction.COMMIT))):
                raise ValueError('No remaining commitment budget')
        return result, self.executor.reward(cost)

    def _specs(self, state):
        return tuple(dict.fromkeys(s for s in self.environment.operations(state) if self.environment.available(state, s)))

    def _candidates(self, state):
        yield EditAction(Instruction.COMMIT)
        if state.depth >= self.config['max_edit_depth'] - 1:
            return
        graph = state.graph
        specs = self._specs(state)
        predicates = tuple(dict.fromkeys(self.environment.predicates(state)))
        sources = [i for i, v in graph.vertices.items() if v.spec.operation == Operation.EXPOSE]
        if len(graph.vertices) < self.config['max_vertices']:
            for spec in specs:
                for parents in self._parents(state, spec):
                    guard = self._guard(state, parents)
                    yield EditAction(Instruction.INSERT, spec, parents, guard)
                    for source in sources:
                        for predicate in predicates:
                            branch_guard = and_guard(guard, ((Condition(source, predicate),),))
                            if branch_guard != guard:
                                yield EditAction(Instruction.BRANCH, spec, parents, branch_guard)
        ids = list(graph.vertices)
        for p, a in enumerate(ids):
            if graph.vertices[a].spec.operation in DETERMINISTIC:
                for b in ids[p + 1:]:
                    if graph.vertices[b].spec.operation in DETERMINISTIC and state.signature(a, True) == state.signature(b, True):
                        yield EditAction(Instruction.MERGE, target=a, other=b)
            if not self._mutable(state, a):
                continue
            v = graph.vertices[a]
            yield EditAction(Instruction.REPAIR, target=a, delete=True)
            for spec in specs:
                if spec.output_kind != v.spec.output_kind:
                    continue
                for parents in self._parents(state, spec, a):
                    base_guard = self._guard(state, parents)
                    guards = [base_guard, and_guard(v.guard, base_guard)]
                    guards.extend(and_guard(base_guard, ((Condition(source, predicate),),)) for source in sources if source != a for predicate in predicates)
                    for guard in dict.fromkeys(guards):
                        if (spec, parents, guard) != (v.spec, v.parents, v.guard):
                            yield EditAction(Instruction.REPAIR, spec, parents, guard, target=a)

    def admissible(self, state):
        if state.phase != 'edit' or state.terminal:
            return ()
        actions = []
        for action in dict.fromkeys(self._candidates(state)):
            try:
                self.apply(state, action)
            except (ValueError, KeyError):
                continue
            actions.append(action)
        return tuple(actions)
