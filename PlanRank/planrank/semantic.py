from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


class QwenSemanticEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config['backbone'])
        self.tokenizer.padding_side = 'right'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {'torch_dtype': getattr(torch, config['backbone_dtype'])}
        if config['backbone_device_map'] is not None:
            kwargs['device_map'] = config['backbone_device_map']
        self.backbone = AutoModel.from_pretrained(config['backbone'], **kwargs)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        if not config['freeze_backbone']:
            raise ValueError('This implementation uses a frozen semantic backbone')
        self.output_dim = self.backbone.config.hidden_size
        self.max_length = config['semantic_max_length']
        self.batch_size = config['semantic_batch_size']
        self.cache_size = config['semantic_cache_size']
        self.cache = OrderedDict()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode(self, texts):
        texts = list(texts)
        if not texts:
            return torch.empty((0, self.output_dim))
        results = {}
        missing = []
        for text in dict.fromkeys(texts):
            if text in self.cache:
                self.cache.move_to_end(text)
                results[text] = self.cache[text]
            else:
                missing.append(text)
        device = self.backbone.get_input_embeddings().weight.device
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i:i + self.batch_size]
            inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors='pt').to(device)
            outputs = self.backbone(**inputs, use_cache=False).last_hidden_state
            positions = inputs['attention_mask'].sum(dim=1) - 1
            pooled = outputs[torch.arange(len(batch), device=outputs.device), positions.to(outputs.device)].float().cpu()
            for text, vector in zip(batch, pooled):
                results[text] = vector
                if self.cache_size > 0:
                    self.cache[text] = vector
                    while len(self.cache) > self.cache_size:
                        self.cache.popitem(last=False)
        return torch.stack([results[text] for text in texts])
