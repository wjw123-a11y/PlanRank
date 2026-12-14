from __future__ import annotations

import math
from dataclasses import asdict

import torch
from torch import nn
from torch.distributions import Categorical

from .semantic import QwenSemanticEncoder
from .state import Instruction, Operation, canonical


OPERATIONS = tuple(Operation)
INSTRUCTIONS = tuple(Instruction)


def semantic_text(value):
    return canonical(value)


class GraphAttentionLayer(nn.Module):
    def __init__(self, hidden, heads, ff, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.out = nn.Linear(hidden, hidden)
        self.edge_bias = nn.Embedding(16, heads)
        self.predicate_bias = nn.Linear(hidden, heads, bias=False)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, hidden))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_types, predicates):
        n, hidden = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(n, 3, self.heads, self.head_dim).permute(1, 2, 0, 3).unbind(0)
        bias = self.edge_bias(edge_types).permute(2, 0, 1)
        for (i, j), embedding in predicates.items():
            contribution = self.predicate_bias(embedding)
            bias[:, i, j] = bias[:, i, j] + contribution
        attention = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        out = (self.dropout(attention.softmax(dim=-1)) @ v).transpose(0, 1).reshape(n, hidden)
        x = x + self.dropout(self.out(out))
        return x + self.dropout(self.ff(self.norm2(x)))


class GraphTransformer(nn.Module):
    def __init__(self, semantic_dim, config, max_depth):
        super().__init__()
        h = config['hidden_dim']
        self.max_depth = max_depth
        self.semantic_projection = nn.Linear(semantic_dim, h)
        self.operation_embedding = nn.Embedding(len(OPERATIONS) + 1, h)
        self.status_embedding = nn.Embedding(4, h)
        self.position_embedding = nn.Embedding(65, h)
        self.state_projection = nn.Linear(10, h)
        self.layers = nn.ModuleList(GraphAttentionLayer(h, config['attention_heads'], config['feedforward_dim'], config['dropout']) for _ in range(config['graph_layers']))
        self.final_norm = nn.LayerNorm(h)

    @property
    def device(self):
        return self.semantic_projection.weight.device

    def forward(self, state, semantic):
        ids = state.graph.topological()
        index = {i: p + 1 for p, i in enumerate(ids)}
        ready = set(state.graph.frontier(state.ledger))
        history = [state.ledger.observations[i].output for i in state.history]
        context_texts = [semantic_text({'query': state.query}), semantic_text({'history': history}), semantic_text({'candidates': state.candidates}), semantic_text({'external': state.external}), semantic_text({'progress': state.progress})]
        texts = []
        ops, statuses = [len(OPERATIONS)], [3]
        for i in ids:
            vertex = state.graph.vertices[i]
            record = state.ledger.completed.get(i)
            texts.extend((semantic_text({'operation': asdict(vertex.spec), 'guard': [[asdict(c) for c in clause] for clause in vertex.guard], 'versions': state.input_versions(vertex.spec)}), semantic_text({'output': record.output if record else None})))
            ops.append(OPERATIONS.index(vertex.spec.operation))
            statuses.append(2 if record is not None else 1 if i in ready else 0)
        encoded = self.semantic_projection(semantic.encode(context_texts + texts).to(self.device))
        x = torch.cat((encoded[:len(context_texts)].mean(dim=0, keepdim=True), encoded[len(context_texts):].reshape(len(ids), 2, encoded.shape[-1]).mean(dim=1)), dim=0)
        positions = torch.arange(len(ops), device=self.device).clamp_max(self.position_embedding.num_embeddings - 1)
        x = x + self.operation_embedding(torch.tensor(ops, device=self.device)) + self.status_embedding(torch.tensor(statuses, device=self.device)) + self.position_embedding(positions)
        ratios = [a / max(b, 1e-9) for a, b in zip(state.budget.values, state.initial_budget.values)]
        numerical = ratios + [state.progress, float(state.phase == 'execute'), state.depth / self.max_depth, state.operation_calls / max(1, state.operation_limit), float(state.tool_budget is not None), (state.tool_budget or 0.) / max(1, state.operation_limit)]
        context = self.state_projection(torch.tensor(numerical, device=self.device, dtype=x.dtype))
        x = x + context.unsqueeze(0)
        types = torch.zeros((len(ops), len(ops)), dtype=torch.long, device=self.device)
        predicate_texts = {}
        for i in ids:
            v = state.graph.vertices[i]
            j = index[i]
            for parent in v.parents:
                p = index[parent]
                types[j, p] |= 1
                types[p, j] |= 2
            for source in v.sources:
                p = index[source]
                types[j, p] |= 4
                types[p, j] |= 8
                conditions = [[asdict(c.predicate) for c in clause if c.source == source] for clause in v.guard]
                predicate_texts[j, p] = semantic_text(conditions)
                predicate_texts[p, j] = semantic_text(conditions)
        predicates = {}
        if predicate_texts:
            embeddings = self.semantic_projection(semantic.encode(list(predicate_texts.values())).to(self.device))
            predicates = dict(zip(predicate_texts, embeddings))
        for layer in self.layers:
            x = layer(x, types, predicates)
        x = self.final_norm(x)
        return x[0], x, index


class SynthesisActor(nn.Module):
    def __init__(self, semantic_dim, config, max_depth):
        super().__init__()
        h = config['hidden_dim']
        self.encoder = GraphTransformer(semantic_dim, config, max_depth)
        self.instruction_head = nn.Linear(h, len(INSTRUCTIONS))
        self.instruction_embedding = nn.Embedding(len(INSTRUCTIONS), h)
        self.action_projection = nn.Linear(semantic_dim, h)
        self.reference_query = nn.Linear(h * 2, h)
        self.reference_key = nn.Linear(h, h)
        self.parameter_head = nn.Sequential(nn.Linear(h * 4, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, state, actions, semantic):
        if not actions:
            raise ValueError('No admissible actions')
        z, nodes, index = self.encoder(state, semantic)
        device = z.device
        instruction_ids = torch.tensor([INSTRUCTIONS.index(a.instruction) for a in actions], device=device)
        instruction_logits = self.instruction_head(z)
        mask = torch.zeros(len(INSTRUCTIONS), dtype=torch.bool, device=device)
        mask[instruction_ids] = True
        instruction_logp = instruction_logits.masked_fill(~mask, -torch.inf).log_softmax(dim=0)
        action_features = self.action_projection(semantic.encode([semantic_text(asdict(a)) for a in actions]).to(device))
        instructions = self.instruction_embedding(instruction_ids)
        queries = self.reference_query(torch.cat([action_features, instructions], dim=-1))
        keys = self.reference_key(nodes)
        reference_mask = torch.zeros((len(actions), len(nodes)), dtype=torch.bool, device=device)
        for i, action in enumerate(actions):
            refs = [index[r] for r in action.referenced_vertices()]
            reference_mask[i, refs or [0]] = True
        scores = (queries @ keys.T / math.sqrt(z.numel())).masked_fill(~reference_mask, -torch.inf)
        references = scores.softmax(dim=-1) @ nodes
        logits = self.parameter_head(torch.cat([z.expand(len(actions), -1), instructions, action_features, references], dim=-1)).squeeze(-1)
        joint = torch.empty_like(logits)
        for instruction in range(len(INSTRUCTIONS)):
            group = instruction_ids == instruction
            if group.any():
                joint[group] = instruction_logp[instruction] + logits[group].log_softmax(dim=0)
        return joint


class ExecutionCritic(nn.Module):
    def __init__(self, semantic_dim, config, max_depth):
        super().__init__()
        h = config['hidden_dim']
        self.encoder = GraphTransformer(semantic_dim, config, max_depth)
        self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, state, semantic):
        z, _, _ = self.encoder(state, semantic)
        return self.head(z).squeeze(-1)


class PlanRankModel(nn.Module):
    def __init__(self, config, semantic=None):
        super().__init__()
        m = config['model']
        self.semantic = semantic if semantic is not None else QwenSemanticEncoder(m)
        self.semantic.requires_grad_(False)
        self.semantic.eval()
        self.actor = SynthesisActor(self.semantic.output_dim, m, config['planning']['max_edit_depth'])
        self.critic = ExecutionCritic(self.semantic.output_dim, m, config['planning']['max_edit_depth'])
        device = m['device']
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.actor.to(device)
        self.critic.to(device)

    def train(self, mode=True):
        self.training = mode
        self.actor.train(mode)
        self.critic.train(mode)
        self.semantic.eval()
        return self

    def policy(self, state, actions):
        return self.actor(state, actions, self.semantic)

    def value(self, state):
        return self.critic(state, self.semantic)

    def sample(self, state, actions):
        logp = self.policy(state, actions)
        i = Categorical(logits=logp).sample()
        return int(i.item()), logp[i]

    def checkpoint(self):
        return {'actor': self.actor.state_dict(), 'critic': self.critic.state_dict()}

    def load_checkpoint(self, checkpoint):
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
