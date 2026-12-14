from pathlib import Path
import yaml

from .state import Instruction, Resources


def load_config(path):
    with Path(path).open(encoding='utf-8') as f:
        config = yaml.safe_load(f)
    validate_config(config)
    return config


def validate_config(config):
    model, planning, ppo = (config[k] for k in ('model', 'planning', 'ppo'))
    for key in ('hidden_dim', 'attention_heads', 'graph_layers', 'feedforward_dim', 'semantic_max_length', 'semantic_batch_size'):
        if model[key] < 1:
            raise ValueError(key)
    if model['hidden_dim'] % model['attention_heads'] or not 0 <= model['dropout'] < 1:
        raise ValueError('Invalid graph transformer configuration')
    for key in ('beam_width', 'max_edit_depth', 'max_vertices', 'edit_proposals_per_state', 'search_operation_budget', 'costbench_tool_budget', 'max_transitions'):
        if planning[key] < 1:
            raise ValueError(key)
    if set(planning['edit_costs']) != {i.value for i in Instruction} or any(v < 0 for v in planning['edit_costs'].values()):
        raise ValueError('Invalid editing costs')
    for key in ('budget', 'normalization', 'cache_hit_cost'):
        values = Resources.from_mapping(config['resources'][key])
        if key == 'normalization' and min(values.values) <= 0:
            raise ValueError('Normalization must be positive')
    if not 0 <= ppo['gamma'] <= 1 or not 0 <= ppo['gae_lambda'] <= 1 or not 0 < ppo['clip_epsilon'] < 1:
        raise ValueError('Invalid PPO configuration')
    if min(ppo['epochs'], ppo['minibatch_size'], ppo['max_grad_norm'], ppo['actor_learning_rate'], ppo['critic_learning_rate'], ppo['rollout_batch_size']) <= 0:
        raise ValueError('Invalid PPO optimization configuration')
    if set(config['reward']) != {'completion', 'progress', 'relevance', 'cost'} or min(config['reward'].values()) < 0:
        raise ValueError('Invalid reward weights')
