import math

import torch
from torch import nn
from torch.nn import functional as F


MODES = ('text', 'audio', 'visual')


class UnifiedCenteredMemoryBank:
    @torch.no_grad()
    def __init__(self, features, encoder, plan):
        projected = torch.cat([encoder.project(part) for part in features.split(256)])
        self.features = features.half()
        self.centers = []
        self.keys = []
        for space in (features, projected):
            center = space.mean(0)
            unit = F.normalize(space - center, dim=-1)
            keys = unit.permute(1, 2, 0, 3).half().contiguous()
            self.centers.append(center)
            self.keys.append(keys)
            if not torch.isfinite(center).all() or not torch.isfinite(keys).all():
                raise ValueError('Nonfinite centered bank')
        if not torch.isfinite(self.features).all():
            raise ValueError('Nonfinite donors')
        self.k, self.temp = plan['top_k'], plan['temperature']

    @torch.no_grad()
    def retrieve(self, lsr, visible, encoder, exclude_ids):
        similarity = 0
        for space, center, keys in zip((lsr, encoder.project(lsr)), self.centers, self.keys):
            query = F.normalize(space - center, dim=-1).permute(1, 2, 0, 3).half()
            cosine = (query @ keys.transpose(-1, -2)).float().clamp(-1., 1.)
            label_sim = (cosine * visible.T[:, None, :, None]).sum(0).transpose(0, 1)
            label_sim = label_sim / visible.sum(1)[:, None, None]
            similarity = similarity + .25 * (label_sim + label_sim.mean(1, keepdim=True))
        if exclude_ids is not None:
            similarity[torch.arange(len(lsr), device=lsr.device), :, exclude_ids] = -torch.inf
        values, ids = similarity.topk(self.k, -1)
        if exclude_ids is not None and (ids == exclude_ids[:, None, None]).any():
            raise ValueError('Self retrieval')
        weights = (values / self.temp).softmax(-1)
        label_ids = torch.arange(lsr.size(2), device=lsr.device)[None, :, None]
        donors = self.features.permute(0, 2, 1, 3)[ids, label_ids].float()
        donors = torch.einsum('blk,blkmd->bmld', weights, donors)
        stats = torch.stack((values[:, :, 0], (weights * values).sum(-1),
                             1 + (weights * weights.clamp_min(1e-9).log()).sum(-1) / math.log(self.k)), -1)
        return encoder.decode(encoder.project(donors)), stats


class Recovery(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.donor_gate = nn.ModuleList(nn.Linear(3, 1) for _ in MODES)
        self.context_score = nn.ModuleList(nn.Linear(hidden, 1, bias=False) for _ in MODES)
        self.hmg = nn.ModuleList(nn.Sequential(nn.Linear(2 * hidden + 3, width), nn.GELU(),
                                                nn.Linear(width, hidden)) for _ in MODES)
        self.strength = nn.Parameter(torch.zeros(3))

    def forward(self, own, visible, donor_own, stats, baseline):
        outputs = []
        for target in range(3):
            weights = self.context_score[target](own).masked_fill(~visible[:, :, None, None], -torch.inf).softmax(1)
            context = (weights * own).sum(1)
            donor = self.donor_gate[target](stats).sigmoid() * donor_own[:, target]
            candidate = donor + self.hmg[target](torch.cat((donor, context, stats), -1))
            anchor = baseline[:, target]
            outputs.append(torch.where(visible[:, target, None, None], anchor,
                                       anchor + self.strength[target] * (candidate - anchor)))
        return torch.stack(outputs, 1)


class EndToEnd(nn.Module):
    def __init__(self, c0, arm, plan):
        super().__init__()
        self.c0 = c0
        self.adapter = Recovery(c0.task_config.hidden_size, plan['width']) if arm == 'E2E_M1M3' else None
        self.freeze_unused = plan['freeze_unused_poolers']

    def stage(self, warmup):
        self.train()
        self.c0.requires_grad_(not warmup).train(not warmup)
        if self.freeze_unused:
            for name in MODES:
                getattr(self.c0, name).pooler.requires_grad_(False)

    def encode(self, batch, visible):
        results = []
        for index, (name, offset) in enumerate(zip(MODES, (0, 4, 2))):
            raw, mask = batch[offset:offset + 2]
            raw = raw.masked_fill(~visible[:, index, None, None], 0.)
            hidden, _ = getattr(self.c0, name)(getattr(self.c0, name + '_norm')(raw), mask,
                                               output_all_encoded_layers=False)
            result, _ = getattr(self.c0, name + '_attention')(hidden, (1 - mask).bool())
            results.append(result)
        return torch.stack(results, 1)

    def transform(self, value, prefix):
        return torch.stack([getattr(self.c0, prefix + name)(value[:, index])
                            for index, name in enumerate(MODES)], 1)

    def project(self, value):
        return self.transform(value, 'proj_')

    def decode(self, value):
        return self.transform(value, 'de_proj_')

    def classify(self, lsr, visible, bank=None, exclude_ids=None):
        model = self.c0
        latent = self.project(lsr)
        own = self.decode(latent)
        protos = torch.stack([torch.stack((getattr(model, name + '_pos_protos'),
                                           getattr(model, name + '_neg_protos')), 1) for name in MODES])
        sims = torch.einsum('bmld,mlsd->bmls', F.normalize(latent, dim=-1), protos).softmax(-1)
        padding = self.decode(torch.where((sims[..., 0] > sims[..., 1])[..., None],
                                          protos[:, :, 0], protos[:, :, 1]))
        text, audio, visual = own.unbind(1)
        alpha = torch.stack((model.va2t(torch.cat((padding[:, 0], visual, audio), -1)),
                             model.tv2a(torch.cat((text, visual, padding[:, 1]), -1)),
                             model.ta2v(torch.cat((text, padding[:, 2], audio), -1))), 1)
        if self.adapter is not None and not visible.all():
            donor, stats = bank.retrieve(lsr, visible, self, exclude_ids)
            alpha = self.adapter(own, visible, donor, stats, alpha)
        joined = torch.cat((alpha[:, 0], alpha[:, 2], alpha[:, 1]), -1)
        beta = torch.stack((model.va2t(joined), model.ta2v(joined), model.tv2a(joined)), 1)
        classifiers = torch.stack((model.text_clf_weight, model.visual_clf_weight, model.audio_clf_weight))
        logits = torch.einsum('bmld,mld->bml', beta, classifiers).amax(1)
        agg = model.agg(beta.flatten(2))
        return logits, agg, alpha

    def forward(self, batch, visible, bank=None, exclude_ids=None):
        return self.classify(self.encode(batch, visible), visible, bank, exclude_ids)
