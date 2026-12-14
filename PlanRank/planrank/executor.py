from __future__ import annotations

import math

from .state import DETERMINISTIC, Operation, Record, Resources, SearchState, canonical


class Executor:
    def __init__(self, environment, config):
        self.environment = environment
        self.config = config
        self.normalization = Resources.from_mapping(config['resources']['normalization'])
        self.cache_cost = Resources.from_mapping(config['resources']['cache_hit_cost'])

    def initialize(self, query, budget=None, costbench=False):
        context = self.environment.initialize(query)
        budget = budget if budget is not None else Resources.from_mapping(self.config['resources']['budget'])
        state = SearchState(query, budget, budget, candidates=context.candidates, progress=context.progress,
                            operation_limit=self.config['planning']['search_operation_budget'],
                            tool_budget=float(self.config['planning']['costbench_tool_budget']) if costbench else None)
        state.update_external(dict(context.external, query=query))
        return state

    def reward(self, cost, completion=False, progress=0., relevance=0.):
        w = self.config['reward']
        return w['completion'] * float(completion) + w['progress'] * progress + w['relevance'] * relevance - w['cost'] * cost.normalized(self.normalization)

    def cache_record(self, state, vertex):
        if vertex.spec.operation in DETERMINISTIC:
            return state.ledger.cache.get(state.signature(vertex.id))
        return None

    def cost(self, state, vertex):
        return self.cache_cost if self.cache_record(state, vertex) is not None else self.environment.cost(state, vertex.spec)

    def tool_cost(self, cost):
        return cost.values[0] + cost.values[1] + cost.values[3]

    def feasible(self, state, vertex):
        cached = self.cache_record(state, vertex) is not None
        if not cached and (not self.environment.available(state, vertex.spec) or state.operation_calls >= state.operation_limit):
            return False
        cost = self.cost(state, vertex)
        return state.budget.allows(cost) and (state.tool_budget is None or self.tool_cost(cost) <= state.tool_budget + 1e-9)

    def frontier(self, state):
        return tuple(i for i in state.graph.frontier(state.ledger) if self.feasible(state, state.graph.vertices[i]))

    def schedule(self, state):
        ready = self.frontier(state)
        return ready[0] if ready else None

    def repair_state(self, state):
        state.invalidate()
        state.phase = 'edit'
        state.depth = 0
        return state

    def step(self, state):
        if state.terminal or state.phase != 'execute':
            raise ValueError('Not an executable decision state')
        result = state.clone()
        vertex_id = self.schedule(result)
        if vertex_id is None:
            return self.repair_state(result), 0.
        vertex = result.graph.vertices[vertex_id]
        cost = self.cost(result, vertex)
        result.budget = result.budget.spend(cost)
        if result.tool_budget is not None:
            result.tool_budget = max(0., result.tool_budget - self.tool_cost(cost))
        cached = self.cache_record(result, vertex)
        if cached is not None:
            result.ledger.completed[vertex_id] = cached
            result.ledger.cache_hits += 1
            return result, self.reward(cost)
        inputs = tuple(result.ledger.completed[i].output for i in vertex.parents)
        signature = result.signature(vertex_id)
        versions = result.input_versions(vertex.spec)
        outcome = self.environment.execute(result, vertex, inputs)
        if not math.isfinite(outcome.relevance) or (outcome.progress is not None and not math.isfinite(outcome.progress)):
            raise ValueError('Non-finite execution reward')
        result.operation_calls += 1
        result.ledger.executions += 1
        observation_id = None
        if vertex.spec.operation not in DETERMINISTIC:
            observation_id = result.ledger.next_observation_id
            result.ledger.next_observation_id += 1
            signature = ('observation', observation_id)
        record = Record(signature, versions, canonical(outcome.output), observation_id)
        result.ledger.completed[vertex_id] = record
        if observation_id is None:
            result.ledger.cache[signature] = record
        else:
            result.ledger.observations[observation_id] = record
            result.history += (observation_id,)
        old_progress = result.progress
        if outcome.progress is not None:
            result.progress = float(outcome.progress)
        if outcome.candidates is not None:
            result.candidates = outcome.candidates
        changed = result.update_external(outcome.external_updates, outcome.changed_keys)
        invalidated = result.invalidate() if changed else set()
        result.terminal = bool(outcome.terminal or outcome.success or vertex.spec.operation == Operation.TERMINATE)
        result.success = bool(outcome.success)
        if result.terminal:
            result.reason = 'success' if result.success else 'terminated'
        elif invalidated or outcome.needs_adaptation or changed:
            self.repair_state(result)
        relevance = outcome.relevance if vertex.spec.operation == Operation.EXPOSE else 0.
        return result, self.reward(cost, outcome.success, result.progress - old_progress, relevance)
