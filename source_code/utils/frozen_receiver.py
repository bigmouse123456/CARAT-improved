"""F1: train only the existing G2 generator against an immutable C0 receiver.

Read-only hooks expose existing inference stages; no CARAT forward, losses,
weights, queues or prototype updates are changed. All public tuples use T/A/V.
"""
import hashlib
import torch
from torch.nn import functional as F
from models.alpha_generator import missing_alpha_bce

PREFIX = 'alpha_evidence_generator.'


def receiver_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith(PREFIX):
            tensor = value.detach().cpu().contiguous()
            digest.update(name.encode())
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def freeze_receiver(model):
    if model.alpha_generator_mode != 'cross_attention':
        raise ValueError('F1 requires the existing cross_attention generator')
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(PREFIX))
        parameter.grad = None
    model.eval()
    model.alpha_evidence_generator.train()
    return [p for p in model.parameters() if p.requires_grad]


class FrozenReceiver:
    """Keep autograd through frozen beta/aggregation; never use training=True."""
    def __init__(self, model):
        self.model = model
        self.parameters = freeze_receiver(model)
        if not self.parameters:
            raise ValueError('No trainable generator parameters')
        self.reference_digest = receiver_digest(model)

    def assert_unchanged(self):
        if receiver_digest(self.model) != self.reference_digest:
            raise AssertionError('C0 receiver parameters or buffers changed')
        for name, parameter in self.model.named_parameters():
            if not name.startswith(PREFIX) and (parameter.requires_grad or parameter.grad is not None):
                raise AssertionError('Unexpected receiver gradient: ' + name)

    def forward(self, batch, label_input, label_mask, available, enabled=True):
        model = self.model
        model.eval()  # Includes dropout/BatchNorm, independent of the forward flag.
        model.alpha_evidence_generator.train(torch.is_grad_enabled() and enabled)
        maps = {name: [] for name in ('va2t', 'tv2a', 'ta2v')}
        pools = []
        handles = []
        for name in maps:
            def hook(module, inputs, output, key=name):
                maps[key].append((inputs[0], output))
            handles.append(getattr(model, name).register_forward_hook(hook))
        handles.append(model.max_pool.register_forward_pre_hook(lambda module, inputs: pools.append(inputs[0])))
        previous = model.alpha_generator_mode
        model.alpha_generator_mode = 'cross_attention' if enabled else 'control'
        try:
            pred, labels, scores = model(*batch[:6], label_input, label_mask,
                groundTruth_labels=batch[6], training=False, modality_available=available)
        finally:
            model.alpha_generator_mode = previous
            for handle in handles:
                handle.remove()
        if any(len(items) != 2 for items in maps.values()) or len(pools) != 3:
            raise AssertionError('Unexpected original CARAT stage layout')
        beta_input = maps['va2t'][1][0]
        for name in ('tv2a', 'ta2v'):
            if not torch.equal(beta_input.detach(), maps[name][1][0].detach()):
                raise AssertionError('Beta reconstruction inputs disagree')
        text, visual, audio = beta_input.chunk(3, dim=-1)
        return dict(predictions=pred, labels=labels, scores=scores,
            alpha=(text, audio, visual),
            beta=tuple(maps[name][1][1] for name in ('va2t', 'tv2a', 'ta2v')),
            alpha_logits=tuple(pools[1][..., i] for i in (0, 2, 1)),
            beta_logits=tuple(pools[2][..., i] for i in (0, 2, 1)),
            beta_input=beta_input)


def f1_objective(stages, available, alpha_weight=.1):
    # The original final output averages two probability branches. BCE on this
    # probability is intentional; do not pass it to BCEWithLogitsLoss.
    final = F.binary_cross_entropy(stages['scores'], stages['labels'].float())
    alpha = missing_alpha_bce(stages['alpha_logits'], stages['labels'], available)
    return final + alpha_weight * alpha, final, alpha


def assert_replacement(on, off, available):
    for index, (new, old) in enumerate(zip(on['alpha'], off['alpha'])):
        if not torch.equal(new[available[:, index]], old[available[:, index]]):
            raise AssertionError('Observed alpha was replaced')
    if bool(available.all()):
        for key in ('beta_input', 'scores', 'predictions'):
            if not torch.equal(on[key], off[key]):
                raise AssertionError('Complete-input bypass changed ' + key)


def gradient_diagnostics(total_final, alpha_loss, stages, parameters, alpha_weight=.1):
    """Sampled diagnostics before backward; no gradient modification."""
    parameters = tuple(parameters)
    grads_final = torch.autograd.grad(total_final, parameters, retain_graph=True, allow_unused=True)
    grads_alpha = torch.autograd.grad(alpha_weight * alpha_loss, parameters, retain_graph=True, allow_unused=True)
    def norm(values):
        return sum(float(g.detach().double().square().sum()) for g in values if g is not None) ** .5
    nf, na = norm(grads_final), norm(grads_alpha)
    dot = sum(float((x.detach().double() * y.detach().double()).sum())
        for x, y in zip(grads_final, grads_alpha) if x is not None and y is not None)
    beta_input_grad = torch.autograd.grad(total_final, stages['beta_input'], retain_graph=True, allow_unused=True)
    alpha_logit_grad = torch.autograd.grad(alpha_weight * alpha_loss, stages['alpha_logits'], retain_graph=True, allow_unused=True)
    return dict(generator_grad_final=nf, generator_grad_weighted_alpha=na,
        generator_grad_cosine=dot / (nf * na) if nf and na else None,
        beta_input_grad_final=norm(beta_input_grad), alpha_logits_grad_weighted_aux=norm(alpha_logit_grad))
