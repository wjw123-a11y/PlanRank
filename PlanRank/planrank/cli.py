from __future__ import annotations

import argparse
import importlib
import json
import random
from pathlib import Path

import torch

from .agent import PlanRank
from .config import load_config
from .ppo import PPOTrainer
from .state import Resources


def load_factory(path):
    module, separator, attribute = path.partition(':')
    if not separator:
        raise ValueError('Environment factory must use module:attribute')
    factory = getattr(importlib.import_module(module), attribute)
    if not callable(factory):
        raise TypeError('Environment factory is not callable')
    return factory


def make_state(agent, task):
    budget = Resources.from_mapping(task['budget']) if 'budget' in task else None
    return agent.initialize(task['query'], budget, task.get('costbench', False))


def read_tasks(path):
    tasks = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not tasks or any(not isinstance(t, dict) or not isinstance(t.get('query'), str) for t in tasks):
        raise ValueError('Expected nonempty JSONL with query fields')
    return tasks


def save_checkpoint(path, agent, trainer, update):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save({'model': agent.model.checkpoint(), 'optimizer': trainer.optimizer.state_dict(), 'update': update,
                'trainer_rng': trainer.rng.getstate(), 'config': agent.config}, temporary)
    temporary.replace(path)


def summary(state):
    return {'query': state.query, 'terminal': state.terminal, 'success': state.success, 'reason': state.reason,
            'progress': state.progress, 'operation_calls': state.operation_calls, 'cache_hits': state.ledger.cache_hits,
            'remaining_budget': state.budget.values, 'remaining_tool_budget': state.tool_budget,
            'vertices': len(state.graph.vertices), 'valid_outputs': {str(i): r.output for i, r in state.ledger.completed.items()},
            'observations': {str(i): r.output for i, r in state.ledger.observations.items()}}


def main():
    parser = argparse.ArgumentParser(prog='planrank')
    parser.add_argument('mode', choices=['train', 'infer'])
    parser.add_argument('--config', default='configs/planrank.yaml')
    parser.add_argument('--environment', required=True)
    parser.add_argument('--environment-config')
    parser.add_argument('--tasks', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--output', required=True)
    parser.add_argument('--updates', type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    env_config = json.loads(Path(args.environment_config).read_text(encoding='utf-8')) if args.environment_config else {}
    agent = PlanRank(load_factory(args.environment)(env_config), config)
    tasks = read_tasks(args.tasks)
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        agent.model.load_checkpoint(checkpoint['model'])
    if args.mode == 'train':
        if args.updates < 1:
            parser.error('--updates must be positive')
        trainer = PPOTrainer(agent)
        start = 0
        if checkpoint is not None:
            trainer.optimizer.load_state_dict(checkpoint['optimizer'])
            trainer.rng.setstate(checkpoint['trainer_rng'])
            start = checkpoint['update']
        task_rng = random.Random(config['seed'] + start)
        for update in range(start + 1, start + args.updates + 1):
            rollout = trainer.collect(lambda: make_state(agent, task_rng.choice(tasks)))
            metrics = trainer.update(rollout)
            print(json.dumps({'update': update, **metrics}), flush=True)
            save_checkpoint(args.output, agent, trainer, update)
    else:
        if checkpoint is None:
            parser.error('Inference requires a trained --checkpoint')
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', encoding='utf-8') as stream:
            for task in tasks:
                result = agent.run_state(make_state(agent, task))
                stream.write(json.dumps(summary(result), ensure_ascii=False) + '\n')
                stream.flush()


if __name__ == '__main__':
    main()
