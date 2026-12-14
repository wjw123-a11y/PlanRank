from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .state import EditAction, SearchState


@dataclass
class Transition:
    state: SearchState
    actions: tuple[EditAction, ...]
    action_index: int | None
    old_logp: float | None
    old_value: float
    reward: float
    next_value: float
    terminal: bool
    advantage: float = 0.
    target: float = 0.
    dropout_seed: int | None = None


def compute_gae(trajectory, gamma, gae_lambda):
    advantage = 0.
    for transition in reversed(trajectory):
        live = 0. if transition.terminal else 1.
        delta = transition.reward + gamma * live * transition.next_value - transition.old_value
        advantage = delta + gamma * gae_lambda * live * advantage
        transition.advantage = advantage
        transition.target = transition.old_value + advantage
    return trajectory


class PPOTrainer:
    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model
        self.config = agent.config['ppo']
        self.optimizer = torch.optim.AdamW([
            {'params': self.model.actor.parameters(), 'lr': self.config['actor_learning_rate']},
            {'params': self.model.critic.parameters(), 'lr': self.config['critic_learning_rate']}], weight_decay=self.config['weight_decay'])
        self.rng = random.Random(agent.config['seed'])

    def _actions(self, state):
        return self.agent.editor.admissible(state) if state.phase == 'edit' else ()

    def _policy(self, state, actions, seed):
        device = next(self.model.actor.parameters()).device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            return self.model.policy(state, actions)

    @torch.no_grad()
    def collect_episode(self, state, max_steps=None):
        self.model.train()
        self.model.critic.eval()
        limit = self.agent.config['planning']['max_transitions'] if max_steps is None else min(max_steps, self.agent.config['planning']['max_transitions'])
        trajectory = []
        actions = self._actions(state)
        for step in range(limit):
            if state.terminal or (state.phase == 'edit' and not actions):
                break
            old_value = float(self.model.value(state).item())
            action_index = old_logp = dropout_seed = None
            if state.phase == 'edit':
                dropout_seed = self.rng.randrange(2**31)
                logp = self._policy(state, actions, dropout_seed)
                action_index = int(torch.distributions.Categorical(logits=logp).sample().item())
                old_logp = float(logp[action_index].item())
                successor, reward = self.agent.editor.apply(state, actions[action_index])
            else:
                successor, reward = self.agent.executor.step(state)
            next_actions = self._actions(successor) if not successor.terminal else ()
            if successor.phase == 'edit' and not next_actions and not successor.terminal:
                successor.terminal = True
                successor.reason = 'no_admissible_edit'
            if step + 1 == self.agent.config['planning']['max_transitions'] and not successor.terminal:
                successor.terminal = True
                successor.reason = 'transition_limit'
            next_value = 0. if successor.terminal else float(self.model.value(successor).item())
            trajectory.append(Transition(state, actions, action_index, old_logp, old_value, reward, next_value, successor.terminal, dropout_seed=dropout_seed))
            state, actions = successor, next_actions
            if state.terminal:
                break
        return compute_gae(trajectory, self.config['gamma'], self.config['gae_lambda']), state

    def collect(self, state_factory):
        batch = []
        target = self.config['rollout_batch_size']
        empty = 0
        while len(batch) < target:
            state = state_factory()
            trajectory, _ = self.collect_episode(state, target - len(batch))
            if not trajectory:
                empty += 1
                if empty >= 32:
                    raise RuntimeError('No feasible rollout transitions')
                continue
            empty = 0
            batch.extend(trajectory)
        return batch

    def update(self, transitions):
        if not transitions:
            raise ValueError('Empty rollout')
        self.model.train()
        self.model.critic.eval()
        edit_advantages = [t.advantage for t in transitions if t.action_index is not None]
        mean, std = 0., 1.
        if self.config['normalize_advantage'] and edit_advantages:
            a = torch.tensor(edit_advantages)
            mean, std = float(a.mean()), float(a.std(unbiased=False).clamp_min(1e-8))
        indices = list(range(len(transitions)))
        actor_total = critic_total = 0.
        actor_count = critic_count = 0
        for _ in range(self.config['epochs']):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.config['minibatch_size']):
                batch = [transitions[i] for i in indices[start:start + self.config['minibatch_size']]]
                n_edit = sum(t.action_index is not None for t in batch)
                self.optimizer.zero_grad(set_to_none=True)
                for t in batch:
                    value = self.model.value(t.state)
                    critic_loss = F.mse_loss(value, value.new_tensor(t.target))
                    (critic_loss / len(batch)).backward()
                    critic_total += float(critic_loss.detach())
                    critic_count += 1
                    if t.action_index is not None:
                        logp = self._policy(t.state, t.actions, t.dropout_seed)[t.action_index]
                        ratio = (logp - t.old_logp).exp()
                        advantage = (t.advantage - mean) / std
                        clipped = ratio.clamp(1. - self.config['clip_epsilon'], 1. + self.config['clip_epsilon'])
                        actor_loss = -torch.minimum(ratio * advantage, clipped * advantage)
                        (actor_loss / n_edit).backward()
                        actor_total += float(actor_loss.detach())
                        actor_count += 1
                torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), self.config['max_grad_norm'])
                torch.nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.config['max_grad_norm'])
                self.optimizer.step()
        return {'actor_loss': actor_total / max(1, actor_count), 'critic_loss': critic_total / max(1, critic_count), 'editing_transitions': len(edit_advantages), 'transitions': len(transitions)}
