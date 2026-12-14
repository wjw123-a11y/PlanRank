from __future__ import annotations

from dataclasses import dataclass

import torch

from .state import EditAction, SearchState


@dataclass
class BeamCandidate:
    state: SearchState
    actions: tuple[EditAction, ...]
    discounted_reward: float
    score: float


class ValueGuidedPlanner:
    def __init__(self, model, editor, config):
        self.model = model
        self.editor = editor
        p = config['planning']
        self.width = p['beam_width']
        self.depth = p['max_edit_depth']
        self.proposals = p['edit_proposals_per_state']
        self.gamma = config['ppo']['gamma']

    @torch.no_grad()
    def search(self, state):
        self.model.eval()
        beam = [BeamCandidate(state, (), 0., 0.)]
        committed = []
        for j in range(1, self.depth - state.depth + 1):
            expanded = []
            for candidate in beam:
                actions = self.editor.admissible(candidate.state)
                if not actions:
                    continue
                logp = self.model.policy(candidate.state, actions)
                choices = logp.topk(min(self.proposals, len(actions))).indices.tolist()
                for i in choices:
                    action = actions[i]
                    successor, reward = self.editor.apply(candidate.state, action)
                    accumulated = candidate.discounted_reward + self.gamma ** (j - 1) * reward
                    future = 0. if successor.terminal else float(self.model.value(successor).item())
                    item = BeamCandidate(successor, candidate.actions + (action,), accumulated, accumulated + self.gamma ** j * future)
                    if successor.phase == 'execute':
                        committed.append(item)
                    else:
                        expanded.append(item)
            beam = sorted(expanded, key=lambda c: c.score, reverse=True)[:self.width]
            if not beam:
                break
        return max(committed, key=lambda c: c.score) if committed else None
