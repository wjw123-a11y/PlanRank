from __future__ import annotations

from .editor import GraphEditor
from .executor import Executor
from .model import PlanRankModel
from .planner import ValueGuidedPlanner


class PlanRank:
    def __init__(self, environment, config, model=None):
        self.config = config
        self.executor = Executor(environment, config)
        self.editor = GraphEditor(self.executor, config)
        self.model = model if model is not None else PlanRankModel(config)
        self.planner = ValueGuidedPlanner(self.model, self.editor, config)

    def initialize(self, query, budget=None, costbench=False):
        return self.executor.initialize(query, budget, costbench)

    def run_state(self, state):
        steps = 0
        limit = self.config['planning']['max_transitions']
        while steps < limit:
            if state.terminal:
                return state
            if state.phase == 'edit':
                chosen = self.planner.search(state)
                if chosen is None:
                    state.terminal = True
                    state.reason = 'no_committed_plan'
                    return state
                if steps + len(chosen.actions) > limit:
                    break
                steps += len(chosen.actions)
                state = chosen.state
            else:
                state, _ = self.executor.step(state)
                steps += 1
        state.terminal = True
        state.reason = 'transition_limit'
        return state

    def run(self, query, budget=None, costbench=False):
        return self.run_state(self.initialize(query, budget, costbench))
