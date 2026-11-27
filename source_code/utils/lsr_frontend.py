"""Read only the independent CARAT encoders and label attention modules."""
import torch
from utils.frozen_receiver import receiver_digest


class FrozenLSRFrontend:
    def __init__(self, model):
        if not model.aligned:
            raise ValueError('This diagnostic currently requires aligned MOSEI')
        self.model = model.eval().requires_grad_(False)
        for p in model.parameters():
            p.grad = None
        self.reference_digest = receiver_digest(model)

    @torch.no_grad()
    def extract(self, batch):
        model = self.model.eval()
        t, tm, v, vm, a, am = batch[:6]
        ht, hv, ha = model.get_text_visual_audio_output(
            model.text_norm(t), tm, model.visual_norm(v), vm, model.audio_norm(a), am)
        outputs = [model.text_attention(ht, (1-tm).bool())[0],
                   model.audio_attention(ha, (1-am).bool())[0],
                   model.visual_attention(hv, (1-vm).bool())[0]]
        return torch.stack(outputs, 1)

    def classifier_weights(self):
        return torch.stack([getattr(self.model, m+'_clf_weight').detach().clone()
                            for m in ('text', 'audio', 'visual')])

    def assert_unchanged(self):
        if receiver_digest(self.model) != self.reference_digest:
            raise AssertionError('Frozen C0 parameters or buffers changed')
        if any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise AssertionError('Frozen frontend received gradients')
