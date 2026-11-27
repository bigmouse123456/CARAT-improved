"""Generate all three label-wise alpha representations and retain CARAT beta."""
from copy import deepcopy

import torch
from torch import nn

from models.alpha_hmg_slot import AlphaHMG
from models.joint_donor_es import label_neighbors


class FullDirectAlpha(AlphaHMG):
    def __init__(self, backend, count=4, retrieval_mix=.5):
        super().__init__(count=count)
        self.retrieval_mix = retrieval_mix
        self.install_bank(backend)
        del self.last
        width = self.labels.size(-1)
        hidden = self.embed.in_features
        self.outputs = nn.ModuleList(nn.Linear(width, hidden) for _ in range(3))
        # Internal order T/A/V; CARAT concatenates T/V/A.
        model = backend.model
        self.beta = deepcopy(nn.ModuleList([model.va2t, model.tv2a, model.ta2v])).requires_grad_(True)
        self.weights = nn.ParameterList(nn.Parameter(getattr(model, m+'_clf_weight').detach().clone())
                                        for m in ('text','audio','visual'))
        self.agg = deepcopy(model.agg).requires_grad_(True)

    def generate(self, backend, lsr, available, padding, keys, return_counts=False):
        n, _, labels, _ = lsr.shape
        with torch.no_grad():
            # Retrieval and readout use only truly available features.
            observed = lsr.masked_fill(~available[..., None, None], 0.)
            neighbors = label_neighbors(keys, available, self.count, labels, self.retrieval_mix)
            counts = neighbors.sum(-1)
            weights = neighbors.to(lsr.dtype) / counts.clamp_min(1).unsqueeze(-1)
            pools = torch.einsum('btlj,jmld->btmld', weights, observed)
            has = counts[..., 0] > 0
            reused = pools.sum(1, keepdim=True) / has.sum(1, keepdim=True).clamp_min(1)[..., None, None, None]
            sources = torch.where(available[..., None, None, None], reused, pools)
            use_pool = torch.where(available, has.any(1, keepdim=True), has)
            context = torch.where(use_pool[..., None, None, None], (sources+observed[:, None])*.5, observed[:, None])
            proto = self.read_bank(backend, observed, padding, available)

        # In particular a visible target reads its own real LSR, even if it is the only modality.
        pair_mask = available[:, None, :].expand(-1, 3, -1)
        batch, target, source = pair_mask.nonzero(as_tuple=True)
        label = self.labels[None]
        v = self.token_norm(self.embed(context[batch, target, source]) + self.modality[source, None] + label)
        all_targets = torch.arange(3, device=lsr.device)
        own_view = context[:, all_targets, all_targets]
        q_input = torch.where(available[..., None, None], self.embed(own_view), self.slot(proto))
        route_q = self.token_norm(q_input + self.target[None, :, None] + label)
        q = route_q[batch, target]
        attn, _ = self.first(q, v, v, need_weights=False)
        pair = self.pair_norm(q + attn)
        width = pair.size(-1)
        grid = pair.new_zeros((n*9, labels, width)).index_copy(0, batch*9+target*3+source, pair)
        evidence = grid.view(n*3, 3*labels, width)
        blocked = (~pair_mask[..., None]).expand(-1, -1, -1, labels).reshape(n*3, 3*labels)
        shared = self.shared(self.semantic(observed, available))
        es = self.shared_norm(shared[:, None] + self.target[None, :, None] + label)
        read, _ = self.second(es.reshape(n*3, labels, width), evidence, evidence,
                              key_padding_mask=blocked, need_weights=False)
        features = self.result_norm(es + read.view_as(es))
        # No residual to a prototype, U0, or original alpha output.
        alpha = torch.stack([out(features[:, m]) for m,out in enumerate(self.outputs)], dim=1)
        return (alpha, counts[..., 0]) if return_counts else alpha

    def classify(self, alpha):
        t,a,v = alpha.unbind(1)
        joined = torch.cat((t,v,a),dim=-1)
        bt,ba,bv = (layer(joined) for layer in self.beta)
        branch = torch.stack([torch.einsum('bld,ld->bl',z,w)
                              for z,w in zip((bt,ba,bv),self.weights)],dim=-1)
        main = branch.amax(dim=-1).sigmoid()
        agg = self.agg(torch.stack((bt,bv,ba),dim=1).flatten(2)).sigmoid().mean(1)
        return (main + agg) / 2

    def forward(self, backend, lsr, available, own, padding, variant, keys=None, return_alpha=False, details=False):
        alpha, counts = self.generate(backend, lsr, available, padding, keys, return_counts=True)
        probability = self.classify(alpha)
        if details:
            return {'final': probability}, None, counts
        return (probability, alpha) if return_alpha else probability
