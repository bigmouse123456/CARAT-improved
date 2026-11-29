"""Label-prompt E_S conditions missing LSR reconstruction, without batch mixing.

ES1 retains original hard prototype retrieval. ES2 adds soft positive/negative
retrieval conditioned on E_S. Both preserve the exact-C0 zero-gate anchor.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .c0_gated_lsr import C0GatedReconstructor
from .lsr_completion import validate_inputs


class LabelSharedSemantic(nn.Module):
    """Six label queries read only the current sample's observed LSR tokens."""
    def __init__(self, hidden_size=256, num_labels=6, latent_size=64, heads=4):
        super().__init__()
        if min(hidden_size, num_labels, latent_size, heads) < 1 or latent_size % heads:
            raise ValueError('Positive dimensions and latent_size divisible by heads required')
        self.hidden_size, self.num_labels = hidden_size, num_labels
        with torch.random.fork_rng(devices=[]):
            self.input_maps = nn.ModuleList([nn.Linear(hidden_size, latent_size) for _ in range(3)])
            self.modality_embedding = nn.Parameter(torch.randn(3, latent_size) * .02)
            self.label_embedding = nn.Parameter(torch.randn(num_labels, latent_size) * .02)
            self.prompts = nn.Parameter(torch.randn(num_labels, latent_size) * .02)
            self.token_norm = nn.LayerNorm(latent_size)
            self.query_norm = nn.LayerNorm(latent_size)
            self.cross_attention = nn.MultiheadAttention(latent_size, heads, dropout=0., batch_first=True)
            self.cross_norm = nn.LayerNorm(latent_size)
            self.feed_forward = nn.Sequential(nn.Linear(latent_size, 2 * latent_size), nn.GELU(),
                                               nn.Linear(2 * latent_size, latent_size))
            self.self_norm = nn.LayerNorm(latent_size)
            self.self_attention = nn.MultiheadAttention(latent_size, heads, dropout=0., batch_first=True)
            self.output = nn.Sequential(nn.LayerNorm(latent_size), nn.Linear(latent_size, hidden_size))

    def forward(self, masked_lsr, available):
        validate_inputs(masked_lsr, available)
        if tuple(masked_lsr.shape[1:]) != (3, self.num_labels, self.hidden_size):
            raise ValueError('Unexpected LSR dimensions')
        observed = masked_lsr.detach().masked_fill(~available[:, :, None, None], 0.)
        if not bool(torch.isfinite(observed).all()):
            raise ValueError('Observed LSR must be finite')
        tokens = torch.stack([layer(observed[:, m]) for m, layer in enumerate(self.input_maps)], 1)
        tokens = tokens + self.modality_embedding[None, :, None] + self.label_embedding[None, None]
        tokens = self.token_norm(tokens.flatten(1, 2))
        padding = (~available[:, :, None]).expand(-1, -1, self.num_labels).flatten(1)
        queries = self.prompts[None].expand(len(observed), -1, -1)
        update, _ = self.cross_attention(self.query_norm(queries), tokens, tokens,
                                         key_padding_mask=padding, need_weights=False)
        shared = queries + update
        shared = shared + self.feed_forward(self.cross_norm(shared))
        normalized = self.self_norm(shared)
        update, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        return self.output(shared + update)


class ESPrototypeReconstructor(C0GatedReconstructor):
    def __init__(self, hidden_size=256, num_labels=6, width=128,
                 architecture='es1', latent_size=64, temperature=1.):
        if architecture not in ('es1', 'es2'):
            raise ValueError('Expected es1 or es2')
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Positive finite retrieval temperature required')
        super().__init__(hidden_size, num_labels, width)
        self.architecture, self.temperature = architecture, temperature
        self.shared_semantic = LabelSharedSemantic(hidden_size, num_labels, latent_size)
        with torch.random.fork_rng(devices=[]):
            self.residual_nets = nn.ModuleList([
                nn.Sequential(nn.Linear(3 * hidden_size + 2, width), nn.ReLU(),
                              nn.Linear(width, hidden_size)) for _ in range(3 * num_labels)])
            for network in self.residual_nets:
                nn.init.zeros_(network[-1].weight)
                nn.init.zeros_(network[-1].bias)
        self.prototype_memory = None

    def bind_prototype_memory(self, bank):
        if self.prototype_memory is not None:
            raise RuntimeError('Prototype memory already bound')
        if bank.hidden_size != self.hidden_size or bank.num_labels != self.num_labels:
            raise ValueError('Prototype dimensions do not match E_S')
        # Alias the receiver's frozen bank. Checkpoints include its frozen state;
        # receiver digest checks protect these same tensors throughout training.
        self.prototype_memory = bank
        if self.architecture == 'es2':
            projection_size = bank.prototypes.shape[-1]
            with torch.random.fork_rng(devices=[]):
                self.query_maps = nn.ModuleList([
                    nn.Linear(self.hidden_size, projection_size, bias=False) for _ in range(3)])
            self.query_maps.to(bank.prototypes.device)

    def conditional_prior(self, shared):
        if self.prototype_memory is None or self.architecture != 'es2':
            raise RuntimeError('ES2 requires a bound prototype memory')
        priors, probabilities = [], []
        for m, mapping in enumerate(self.query_maps):
            query = F.normalize(mapping(shared), dim=-1)
            values = self.prototype_memory.prototypes[m].detach()  # labels, signs, projection
            keys = F.normalize(values, dim=-1)
            logits = torch.einsum('bld,lsd->bls', query, keys) / self.temperature
            weights = logits.softmax(-1)  # signs only, never across emotion labels
            selected = torch.einsum('bls,lsd->bld', weights, values)
            # Fixed decoder parameters; retain the graph back to the query.
            priors.append(self.prototype_memory.decoders[m](selected))
            probabilities.append(weights)
        return torch.stack(priors, 1), torch.stack(probabilities, 1)

    def forward(self, masked_lsr, available, prototype_lsr, mode='prototype_residual'):
        validate_inputs(masked_lsr, available)
        if tuple(masked_lsr.shape[1:]) != (3, self.num_labels, self.hidden_size):
            raise ValueError('Unexpected LSR dimensions')
        if prototype_lsr.shape != masked_lsr.shape or prototype_lsr.device != masked_lsr.device:
            raise ValueError('Prototype shape/device mismatch')
        if mode not in ('prototype', 'residual', 'prototype_residual'):
            raise ValueError('Unknown reconstruction mode')
        if not bool(torch.isfinite(masked_lsr).all()) or not bool(torch.isfinite(prototype_lsr).all()):
            raise ValueError('Actual raw-masked C0 anchor and prior must be finite')
        observed = masked_lsr.detach().masked_fill(~available[:, :, None, None], 0.)
        shared = self.shared_semantic(observed, available)
        prior = prototype_lsr.detach()
        conditional_weights = None
        if self.architecture == 'es2' and mode != 'residual':
            prior, conditional_weights = self.conditional_prior(shared)
        if mode == 'prototype':
            delta = torch.zeros_like(prior)
        else:
            outputs = []
            for target in range(3):
                sources = [m for m in range(3) if m != target]
                bits = available[:, sources].to(observed.dtype)[:, None].expand(-1, self.num_labels, -1)
                context = torch.cat([observed[:, m] for m in sources] + [shared, bits], dim=-1)
                labels = [self.residual_nets[target * self.num_labels + c](context[:, c])
                          for c in range(self.num_labels)]
                outputs.append(torch.stack(labels, 1))
            delta = torch.stack(outputs, 1).masked_fill(available[:, :, None, None], 0.)
        candidate = delta if mode == 'residual' else prior + delta
        baseline = masked_lsr.detach()
        candidate = torch.where(available[:, :, None, None], baseline, candidate)
        severity = ((~available).sum(1) - 1).clamp(0, 1)
        gates = self.gate_values.clamp(0., 1.)[severity].masked_fill(available[:, :, None], 0.)
        revised = baseline + gates[..., None] * (candidate - baseline)
        result = dict(reconstruction=revised, residual=revised - baseline, available=available,
                      prototype_lsr=prior, candidate_reconstruction=candidate, candidate_residual=delta,
                      gates=gates, es_representation=shared, mode=mode)
        if conditional_weights is not None:
            result['conditional_prototype_probabilities'] = conditional_weights
        return result
