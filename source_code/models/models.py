from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
from .alpha_supervision import alpha_supervision_losses
from .alpha_generator import (LabelEvidenceGenerator, observed_alpha_mse_legacy_scale,
                              missing_alpha_bce)
from .beta_gate import MissingAwareBetaGate
from .conditional_proto import ConditionalPrototypeQuery
import math
import numpy as np

from .module_encoder import TfModel, TextConfig, VisualConfig, AudioConfig
from .until_module import PreTrainedModel, LayerNorm
from .until_module import getBinaryTensor, CTCModule, MLLinear, MLAttention
import warnings
from .losses import *
from .missing_policy import (validate_availability, contrastive_observation_mask,
                             observed_reconstruction_loss)

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)



class CARATPreTrainedModel(PreTrainedModel, nn.Module):
    def __init__(self, text_config, visual_config, audio_config,*inputs, **kwargs):
        # utilize bert config as base config
        super(CARATPreTrainedModel, self).__init__(visual_config)
        self.text_config = text_config
        self.visual_config = visual_config
        self.audio_config = audio_config
        self.visual = None
        self.audio = None
        self.text = None

    
    @classmethod
    def from_pretrained(cls, text_model_name, visual_model_name, audio_model_name,
                        state_dict=None, cache_dir=None, type_vocab_size=2, *inputs, **kwargs):
        task_config = None
        if "task_config" in kwargs.keys():
            task_config = kwargs["task_config"]
            if not hasattr(task_config, "local_rank"):
                task_config.__dict__["local_rank"] = 0
            elif task_config.local_rank == -1:
                task_config.local_rank = 0
        text_config, _= TextConfig.get_config(text_model_name, cache_dir, type_vocab_size, state_dict=None, task_config=task_config)
        visual_config, _ = VisualConfig.get_config(visual_model_name, cache_dir, type_vocab_size, state_dict=None, task_config=task_config)
        audio_config, _ = AudioConfig.get_config(audio_model_name, cache_dir, type_vocab_size, state_dict=None, task_config=task_config)
        model = cls(text_config, visual_config, audio_config, *inputs, **kwargs)
        if state_dict is not None:
            model = cls.init_preweight(model, state_dict, task_config=task_config)
        return model


class Normalize(nn.Module):
    def __init__(self, dim):
        super(Normalize, self).__init__()
        self.norm2d = LayerNorm(dim)

    def forward(self, inputs):
        inputs = torch.as_tensor(inputs).float()
        inputs = inputs.view(-1, inputs.shape[-2], inputs.shape[-1])
        output = self.norm2d(inputs)
        return output


def show_log(task_config, info):
    if task_config is None or task_config.local_rank == 0:
        logger.warning(info)

def update_attr(target_name, target_config, target_attr_name, source_config, source_attr_name, default_value=None):
    if hasattr(source_config, source_attr_name):
        if default_value is None or getattr(source_config, source_attr_name) != default_value:
            setattr(target_config, target_attr_name, getattr(source_config, source_attr_name))
            show_log(source_config, "Set {}.{}: {}.".format(target_name,
                                                            target_attr_name, getattr(target_config, target_attr_name)))
    return target_config
    
class CARAT(CARATPreTrainedModel):
    def __init__(self, text_config, visual_config, audio_config, task_config):
        super(CARAT, self).__init__(text_config, visual_config, audio_config)
        self.task_config = task_config
        self.num_classes = task_config.num_classes
        self.aligned = task_config.aligned
        self.proto_m = task_config.proto_m
        isolation = getattr(task_config, 'missing_isolation', False)
        self.isolate_prototypes = isolation or getattr(task_config, 'isolate_prototypes', False)
        self.isolate_queue = isolation or getattr(task_config, 'isolate_queue', False)
        self.mask_missing_mse = isolation or getattr(task_config, 'mask_missing_mse', False)
        self.last_missing_metrics = {}
        self.alpha_supervision = getattr(task_config, 'alpha_supervision', 'none')
        self.alpha_distill_weight = getattr(task_config, 'alpha_distill_weight', .3)
        if self.alpha_supervision not in ('none', 'mask', 'distill', 'add'):
            raise ValueError('Unknown alpha_supervision mode')
        if self.alpha_supervision != 'none' and any(getattr(task_config, name, False) for name in
                ('conditional_proto', 'beta_gate', 'use_label_fusion', 'missing_isolation',
                 'isolate_prototypes', 'isolate_queue', 'mask_missing_mse')):
            raise ValueError('E1 excludes C1/C2/fusion/C0-S isolation')
        self.alpha_generator_mode = getattr(task_config, 'alpha_generator', 'none')
        self.alpha_generation_weight = getattr(task_config, 'alpha_generation_weight', .1)
        if self.alpha_generator_mode not in ('none', 'control', 'cross_attention'):
            raise ValueError('Unknown alpha_generator mode')
        if not math.isfinite(self.alpha_generation_weight) or self.alpha_generation_weight < 0:
            raise ValueError('Invalid alpha_generation_weight')
        if self.alpha_generator_mode != 'none' and (self.alpha_supervision != 'none' or any(
                getattr(task_config, name, False) for name in ('conditional_proto', 'beta_gate',
                'use_label_fusion', 'missing_isolation', 'isolate_prototypes', 'isolate_queue', 'mask_missing_mse'))):
            raise ValueError('G1/G2 exclude E1/C1/C2/fusion/isolation')
        self.use_beta_gate = getattr(task_config, "beta_gate", False)
        self.conditional_proto = getattr(task_config, "conditional_proto", False)

        text_config = update_attr("text_config", text_config, "num_hidden_layers",
                                  self.task_config, "text_num_hidden_layers")
        self.text = TfModel(text_config)
        visual_config = update_attr("visual_config", visual_config, "num_hidden_layers",
                                    self.task_config, "visual_num_hidden_layers")
        self.visual = TfModel(visual_config)
        audio_config = update_attr("audio_config", audio_config, "num_hidden_layers",
                                   self.task_config, "audio_num_hidden_layers")
        self.audio = TfModel(audio_config)

        self.text_norm = Normalize(task_config.text_dim)
        self.visual_norm = Normalize(task_config.video_dim)
        self.audio_norm = Normalize(task_config.audio_dim)
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()
        self.criterion_cl = SupConLoss()

        self.apply(self.init_weights)

        self.text_attention = MLAttention(self.num_classes, task_config.hidden_size)
        self.visual_attention = MLAttention(self.num_classes, task_config.hidden_size)
        self.audio_attention = MLAttention(self.num_classes, task_config.hidden_size)

        self.proj_text = MLLinear([task_config.hidden_size, task_config.hidden_size//2], task_config.proj_size)
        self.proj_visual = MLLinear([task_config.hidden_size, task_config.hidden_size//2], task_config.proj_size)
        self.proj_audio = MLLinear([task_config.hidden_size, task_config.hidden_size//2], task_config.proj_size)

        self.de_proj_text = MLLinear([task_config.proj_size, task_config.hidden_size//2], task_config.hidden_size)
        self.de_proj_visual = MLLinear([task_config.proj_size, task_config.hidden_size//2], task_config.hidden_size)
        self.de_proj_audio = MLLinear([task_config.proj_size, task_config.hidden_size//2], task_config.hidden_size)


        self.tv2a = MLLinear([task_config.hidden_size * 3], task_config.hidden_size)
        self.ta2v = MLLinear([task_config.hidden_size * 3], task_config.hidden_size)
        self.va2t = MLLinear([task_config.hidden_size * 3], task_config.hidden_size)
        self.max_pool = nn.MaxPool1d(3)

        self.agg = MLLinear([task_config.hidden_size * self.num_classes, task_config.hidden_size], self.num_classes)

        self.text_clf_weight = nn.Parameter(torch.Tensor(self.num_classes, task_config.hidden_size))
        nn.init.kaiming_uniform_(self.text_clf_weight, a=math.sqrt(5))
        self.visual_clf_weight = nn.Parameter(torch.Tensor(self.num_classes, task_config.hidden_size))
        nn.init.kaiming_uniform_(self.visual_clf_weight, a=math.sqrt(5))
        self.audio_clf_weight = nn.Parameter(torch.Tensor(self.num_classes, task_config.hidden_size))
        nn.init.kaiming_uniform_(self.audio_clf_weight, a=math.sqrt(5))

        self.sigmoid = nn.Sigmoid()

        self.register_buffer('text_pos_protos', torch.zeros(self.num_classes, task_config.proj_size))
        self.register_buffer('text_neg_protos', torch.zeros(self.num_classes, task_config.proj_size))
        self.register_buffer('visual_pos_protos', torch.zeros(self.num_classes, task_config.proj_size))
        self.register_buffer('visual_neg_protos', torch.zeros(self.num_classes, task_config.proj_size))
        self.register_buffer('audio_pos_protos', torch.zeros(self.num_classes, task_config.proj_size))
        self.register_buffer('audio_neg_protos', torch.zeros(self.num_classes, task_config.proj_size))

        self.register_buffer('queue', torch.randn(task_config.moco_queue, task_config.proj_size))
        self.register_buffer("queue_label", torch.randn(task_config.moco_queue, 1))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.queue = F.normalize(self.queue, dim=0)

        if not self.aligned:
            self.a2t_ctc = CTCModule(task_config.audio_dim, 50 if task_config.unaligned_mask_same_length else 500)
            self.v2t_ctc = CTCModule(task_config.video_dim, 50 if task_config.unaligned_mask_same_length else 500)

        if self.conditional_proto:
            self.prototype_query = ConditionalPrototypeQuery(task_config.proj_size)

        if self.use_beta_gate:
            self.reconstruction_source_gate = MissingAwareBetaGate(task_config.hidden_size)
        if self.alpha_generator_mode == 'cross_attention':
            self.alpha_evidence_generator = LabelEvidenceGenerator(task_config.hidden_size,
                self.num_classes, getattr(task_config, 'alpha_generator_width', 128),
                getattr(task_config, 'alpha_generator_heads', 4))

    @torch.no_grad()
    def dequeue_and_enqueue(self, feats, labels):
        feats, labels = feats.detach(), labels.detach()
        batch_size = feats.shape[0]
        if batch_size == 0:
            return
        capacity = self.queue.shape[0]
        if batch_size > capacity:
            # Keep the last capacity entries in their correct ring positions.
            start = (int(self.queue_ptr) + batch_size - capacity) % capacity
            destinations = (torch.arange(capacity, device=self.queue.device) + start) % capacity
            self.queue[destinations] = feats[-capacity:]
            self.queue_label[destinations] = labels[-capacity:]
            self.queue_ptr[0] = (int(self.queue_ptr) + batch_size) % capacity
            return
        ptr = int(self.queue_ptr)
        if ptr + batch_size >= self.task_config.moco_queue:
            self.queue[ptr:,:] = feats[:self.task_config.moco_queue-ptr,:]
            self.queue[:batch_size - self.task_config.moco_queue + ptr,:] = feats[self.task_config.moco_queue-ptr:,:]
            self.queue_label[ptr:, :] = labels[:self.task_config.moco_queue - ptr, :]
            self.queue_label[:batch_size - self.task_config.moco_queue + ptr, :] = labels[self.task_config.moco_queue - ptr:,
                                                                             :]
        else:
            self.queue[ptr:ptr+batch_size, :] = feats
            self.queue_label[ptr:ptr + batch_size, :] = labels
        ptr = (ptr + batch_size) % self.task_config.moco_queue  # move pointer
        self.queue_ptr[0] = ptr


    def get_text_visual_audio_output(self, text, text_mask, visual, visual_mask, audio, audio_mask):
        text_layers, text_pooled_output = self.text(text, text_mask, output_all_encoded_layers=True)
        text_output = text_layers[-1]
        visual_layers, visual_pooled_output = self.visual(visual, visual_mask, output_all_encoded_layers=True)
        visual_output = visual_layers[-1]
        audio_layers, audio_pooled_output = self.audio(audio, audio_mask, output_all_encoded_layers=True)
        audio_output = audio_layers[-1]
        return text_output, visual_output, audio_output

    def get_cl_labels(self, labels, times = 1):
        text_labels = torch.zeros_like(labels) + labels
        visual_labels = torch.zeros_like(labels) + labels
        audio_labels = torch.zeros_like(labels) + labels

        text_cl_labels = torch.zeros_like(text_labels, dtype=torch.long)
        visual_cl_labels = torch.zeros_like(visual_labels, dtype=torch.long)
        audio_cl_labels = torch.zeros_like(audio_labels, dtype=torch.long)

        example_idx, label_idx = torch.where(text_labels >= 0.5)
        text_cl_labels[example_idx, label_idx] = label_idx
        example_idx, label_idx = torch.where(text_labels < 0.5)
        text_cl_labels[example_idx, label_idx] = label_idx + self.num_classes * 1

        example_idx, label_idx = torch.where(visual_labels >= 0.5)
        visual_cl_labels[example_idx, label_idx] = label_idx + self.num_classes * 2
        example_idx, label_idx = torch.where(visual_labels < 0.5)
        visual_cl_labels[example_idx, label_idx] = label_idx + self.num_classes * 3

        example_idx, label_idx = torch.where(audio_labels >= 0.5)
        audio_cl_labels[example_idx, label_idx] = label_idx + self.num_classes * 4
        example_idx, label_idx = torch.where(audio_labels < 0.5)
        audio_cl_labels[example_idx, label_idx] = label_idx + self.num_classes * 5

        cl_labels = torch.stack([text_cl_labels, visual_cl_labels, audio_cl_labels], dim=1)

        cl_labels = cl_labels.to(torch.int)
        if times > 1:
            final_cl_labels = torch.cat([cl_labels, cl_labels], dim=1)
            for i in range(2, times):
                final_cl_labels = torch.cat([final_cl_labels, cl_labels], dim=1)
        else:
            final_cl_labels = cl_labels
        return final_cl_labels

    def get_cl_mask(self, cl_labels, batch_size):
        mask = torch.eq(cl_labels[:batch_size], cl_labels.T).float()
        neg_mask = torch.ones_like(mask)
        return mask, neg_mask

    @torch.no_grad()
    def update_protos(self, pos_protos, neg_protos, feats, gt_labels, observed=None):
        if observed is not None:
            feats, gt_labels = feats[observed], gt_labels[observed]
        b, c = gt_labels.shape[0], gt_labels.shape[1]
        for i in range(b):
            for j in range(c):
                if gt_labels[i][j] == 1:
                    pos_protos[j] = pos_protos[j] * self.proto_m + (1 - self.proto_m) * feats[i][j]
                else:
                    neg_protos[j] = neg_protos[j] * self.proto_m + (1 - self.proto_m) * feats[i][j]

    def forward(self, text, text_mask, visual, visual_mask, audio, audio_mask,
                label_input, label_mask, groundTruth_labels=None, training=True,
                modality_available=None, alpha_reference=None, return_alpha=False):
        if return_alpha and training:
            raise ValueError('Teacher alpha extraction requires training=False')
        # Public availability order is T/A/V; model contrastive order is T/V/A.
        available = validate_availability(modality_available, text.shape[0], text.device)
        if training and self.alpha_supervision in ('distill', 'add') and not bool(available.all()) and alpha_reference is None:
            raise ValueError('Missing E1 teacher alpha reference for missing samples')
        if modality_available is not None:
            text = text.masked_fill(~available[:, 0, None, None], 0)
            audio = audio.masked_fill(~available[:, 1, None, None], 0)
            visual = visual.masked_fill(~available[:, 2, None, None], 0)
        self.last_missing_metrics = {
            'observed_TAV': available.sum(0).detach().cpu().tolist(),
        }
        text = self.text_norm(text)
        visual = self.visual_norm(visual)
        audio = self.audio_norm(audio)
        if self.aligned == False:
            visual, v2t_position = self.v2t_ctc(visual)
            audio, a2t_position = self.a2t_ctc(audio)
        text_output, visual_output, audio_output = self.get_text_visual_audio_output(text, text_mask, visual,
                                                                                     visual_mask, audio,
                                                                                     audio_mask)  # [B, L, D]
        text_lsr, text_attention = self.text_attention(text_output, (1 - text_mask).type(torch.bool))
        visual_lsr, visual_attention = self.visual_attention(visual_output, (1 - visual_mask).type(torch.bool))
        audio_lsr, audio_attention = self.audio_attention(audio_output, (1 - audio_mask).type(torch.bool))

        latent_text = self.proj_text(text_lsr)
        latent_visual = self.proj_visual(visual_lsr)
        latent_audio = self.proj_audio(audio_lsr)
        recon_text = self.de_proj_text(latent_text)
        recon_visual = self.de_proj_visual(latent_visual)
        recon_audio = self.de_proj_audio(latent_audio)


        text_n = F.normalize(latent_text, p=2, dim=-1)
        visual_n = F.normalize(latent_visual, p=2, dim=-1)
        audio_n = F.normalize(latent_audio, p=2, dim=-1)
        if self.conditional_proto:
            text_n, audio_n, visual_n = self.prototype_query(
                (latent_text, latent_audio, latent_visual), available)
        text_protos = torch.stack([self.text_pos_protos, self.text_neg_protos])
        visual_protos = torch.stack([self.visual_pos_protos, self.visual_neg_protos])
        audio_protos = torch.stack([self.audio_pos_protos, self.audio_neg_protos])
        text_sim = torch.einsum('bld,nld->bln', text_n, text_protos)
        visual_sim = torch.einsum('bld,nld->bln', visual_n, visual_protos)
        audio_sim = torch.einsum('bld,nld->bln', audio_n, audio_protos)
        text_sim = torch.softmax(text_sim, dim=-1)
        visual_sim = torch.softmax(visual_sim, dim=-1)
        audio_sim = torch.softmax(audio_sim, dim=-1)
        if not training:
            text_pos_sim, text_neg_sim = text_sim[:, :, 0], text_sim[:, :, 1]
            visual_pos_sim, visual_neg_sim = visual_sim[:, :, 0], visual_sim[:, :, 1]
            audio_pos_sim, audio_neg_sim = audio_sim[:, :, 0], audio_sim[:, :, 1]
            text_pos_mask = (text_pos_sim > text_neg_sim).to(torch.float)
            text_neg_mask = 1 - text_pos_mask
            visual_pos_mask = (visual_pos_sim > visual_neg_sim).to(torch.float)
            visual_neg_mask = 1 - visual_pos_mask
            audio_pos_mask = (audio_pos_sim > audio_neg_sim).to(torch.float)
            audio_neg_mask = 1 - audio_pos_mask
            text_latent_padding = text_pos_mask.unsqueeze(-1) * self.text_pos_protos.unsqueeze(0) + \
                                  text_neg_mask.unsqueeze(-1) * self.text_neg_protos.unsqueeze(0)
            visual_latent_padding = visual_pos_mask.unsqueeze(-1) * self.visual_pos_protos.unsqueeze(0) + \
                                  visual_neg_mask.unsqueeze(-1) * self.visual_neg_protos.unsqueeze(0)
            audio_latent_padding = audio_pos_mask.unsqueeze(-1) * self.audio_pos_protos.unsqueeze(0) + \
                                  audio_neg_mask.unsqueeze(-1) * self.audio_neg_protos.unsqueeze(0)
        else:
            text_latent_padding = torch.einsum('bln,nld->bld', text_sim, text_protos)
            visual_latent_padding = torch.einsum('bln,nld->bld', visual_sim, visual_protos)
            audio_latent_padding = torch.einsum('bln,nld->bld', audio_sim, audio_protos)
        text_padding = self.de_proj_text(text_latent_padding)
        visual_padding = self.de_proj_visual(visual_latent_padding)
        audio_padding = self.de_proj_audio(audio_latent_padding)



        audio_aug = self.tv2a(torch.cat([recon_text, recon_visual, audio_padding], dim=-1))
        visual_aug = self.ta2v(torch.cat([recon_text, visual_padding, recon_audio], dim=-1))
        text_aug = self.va2t(torch.cat([text_padding, recon_visual, recon_audio], dim=-1))
        if self.alpha_generator_mode == 'cross_attention' and not bool(available.all()):
            generated = self.alpha_evidence_generator(
                (text_output, audio_output, visual_output),
                (text_mask, audio_mask, visual_mask), available)
            text_aug, audio_aug, visual_aug = tuple(torch.where(available[:, i, None, None], original, generated[i])
                for i, original in enumerate((text_aug, audio_aug, visual_aug)))
        if self.alpha_generator_mode != 'none':
            self.last_missing_metrics['alpha_generated_pairs'] = (int((~available).sum())
                if self.alpha_generator_mode == 'cross_attention' else 0)
        if return_alpha:
            # Early exit before beta, Shuffle, prototype EMA, contrastive queue or any loss.
            return (text_aug, audio_aug, visual_aug)
        text_clf_out_3 = torch.einsum('bld,ld->bl', text_aug, self.text_clf_weight)
        visual_clf_out_3 = torch.einsum('bld,ld->bl', visual_aug, self.visual_clf_weight)
        audio_clf_out_3 = torch.einsum('bld,ld->bl', audio_aug, self.audio_clf_weight)

        if self.use_beta_gate and not bool(available.all()):
            # Both target and source gate axes are T/V/A; public mask remains T/A/V.
            alpha_tva = (text_aug, visual_aug, audio_aug)
            gates = self.reconstruction_source_gate(alpha_tva, available)
            beta_inputs = [torch.cat([source * gates[:, target, k, None, None]
                for k, source in enumerate(alpha_tva)], dim=-1) for target in range(3)]
            text_beta = self.va2t(beta_inputs[0])
            visual_beta = self.ta2v(beta_inputs[1])
            audio_beta = self.tv2a(beta_inputs[2])
            self.last_missing_metrics['beta_gate_mean_abs_delta'] = float((gates.detach() - 1).abs().mean())
        else:
            audio_beta = self.tv2a(torch.cat([text_aug, visual_aug, audio_aug], dim=-1))
            visual_beta = self.ta2v(torch.cat([text_aug, visual_aug, audio_aug], dim=-1))
            text_beta = self.va2t(torch.cat([text_aug, visual_aug, audio_aug], dim=-1))
        text_clf_out_4 = torch.einsum('bld,ld->bl', text_beta, self.text_clf_weight)
        visual_clf_out_4 = torch.einsum('bld,ld->bl', visual_beta, self.visual_clf_weight)
        audio_clf_out_4 = torch.einsum('bld,ld->bl', audio_beta, self.audio_clf_weight)

        text_clf_out_1 = torch.einsum('bld,ld->bl', text_lsr, self.text_clf_weight)
        visual_clf_out_1 = torch.einsum('bld,ld->bl', visual_lsr, self.visual_clf_weight)
        audio_clf_out_1 = torch.einsum('bld,ld->bl', audio_lsr, self.audio_clf_weight)


        if training:
            latent_aug_text = self.proj_text(text_aug)
            latent_aug_visual = self.proj_visual(visual_aug)
            latent_aug_audio = self.proj_audio(audio_aug)
            latent_beta_text = self.proj_text(text_beta)
            latent_beta_visual = self.proj_visual(visual_beta)
            latent_beta_audio = self.proj_audio(audio_beta)
            total_proj = torch.stack([latent_text, latent_visual, latent_audio,
                                      latent_aug_text, latent_aug_visual, latent_aug_audio,
                                      latent_beta_text, latent_beta_visual, latent_beta_audio], dim=1)
            label_time = 3

            total_proj = total_proj.view(-1, total_proj.shape[-1])
            total_proj = F.normalize(total_proj, dim=-1)
            cl_labels = self.get_cl_labels(groundTruth_labels, times=label_time).view(-1).unsqueeze(-1)
            if self.isolate_queue:
                valid = contrastive_observation_mask(available, self.num_classes)
                total_proj, cl_labels = total_proj[valid], cl_labels[valid]
            self.last_missing_metrics['contrastive_current_entries'] = total_proj.shape[0]
            text_norm = F.normalize(latent_text.data, dim=-1)
            visual_norm = F.normalize(latent_visual.data, dim=-1)
            audio_norm = F.normalize(latent_audio.data, dim=-1)
            cl_feats = torch.cat((total_proj, self.queue.clone().detach()), dim=0)
            total_cl_labels = torch.cat((cl_labels, self.queue_label.clone().detach()), dim=0)
            batch_size = cl_feats.shape[0]
            cl_mask, cl_neg_mask = self.get_cl_mask(total_cl_labels, batch_size)
            cl_loss = self.criterion_cl(cl_feats, cl_mask, cl_neg_mask, batch_size)
            self.dequeue_and_enqueue(total_proj, cl_labels)
            self.update_protos(self.text_pos_protos, self.text_neg_protos, text_norm, groundTruth_labels,
                               available[:, 0] if self.isolate_prototypes else None)
            self.update_protos(self.visual_pos_protos, self.visual_neg_protos, visual_norm, groundTruth_labels,
                               available[:, 2] if self.isolate_prototypes else None)
            self.update_protos(self.audio_pos_protos, self.audio_neg_protos, audio_norm, groundTruth_labels,
                               available[:, 1] if self.isolate_prototypes else None)
        # predict_scores_text4 = self.sigmoid(text_clf_out_4)
        # predict_scores_visual4 = self.sigmoid(visual_clf_out_4)
        # predict_scores_audio4 = self.sigmoid(audio_clf_out_4)
        # # predict_scores_mean = (predict_scores_text4 + predict_scores_visual4 + predict_scores_audio4) / 3


        clf_out_1 = torch.stack([text_clf_out_1, visual_clf_out_1, audio_clf_out_1], dim=-1)
        clf_out_1 = self.max_pool(clf_out_1).squeeze(-1)
        clf_out_3 = torch.stack([text_clf_out_3, visual_clf_out_3, audio_clf_out_3], dim=-1)
        clf_out_3 = self.max_pool(clf_out_3).squeeze(-1)
        clf_out_4 = torch.stack([text_clf_out_4, visual_clf_out_4, audio_clf_out_4], dim=-1)
        clf_out_4 = self.max_pool(clf_out_4).squeeze(-1)
        predict_scores_clf4 = self.sigmoid(clf_out_4)
        # predict_labels_clf4 = getBinaryTensor(predict_scores_clf4, boundary=self.task_config.binary_threshold)
        # max_scores = torch.stack([predict_scores_clf4, predict_scores_clf4, ])
        # max_labels = torch.stack([predict_labels_clf4, predict_labels_clf4, ])
        # predict_labels = torch.stack([max_labels, max_labels], dim=0)
        # predict_scores = torch.stack([max_scores, max_scores], dim=0)


        total_aug = torch.stack([text_beta, visual_beta, audio_beta], dim=1)
        agg_out = self.agg(total_aug.view(total_aug.shape[0], total_aug.shape[1], -1))
        agg_scores = self.sigmoid(agg_out)
        predict_agg_scores = torch.mean(agg_scores, dim=1)
        # predict_agg_labels = getBinaryTensor(predict_agg_scores, boundary=self.task_config.binary_threshold)
        # predict_labels = torch.cat([predict_labels, predict_agg_labels.unsqueeze(0)], dim=0)
        # predict_scores = torch.cat([predict_scores, predict_agg_scores.unsqueeze(0)], dim=0)
        # predict_agg_scores_mean = (predict_agg_scores + predict_scores_mean) / 2
        # predict_agg_labels_mean = getBinaryTensor(predict_agg_scores_mean, boundary=self.task_config.binary_threshold)
        # predict_labels = torch.cat([predict_labels, predict_agg_labels_mean.unsqueeze(0)], dim=0)
        # predict_scores = torch.cat([predict_scores, predict_agg_scores_mean.unsqueeze(0)], dim=0)

        predict_final_scores_mean = (predict_agg_scores + predict_scores_clf4) / 2
        predict_final_labels_mean = getBinaryTensor(predict_final_scores_mean,
                                                  boundary=self.task_config.binary_threshold)
        predict_scores = predict_final_scores_mean
        predict_labels = predict_final_labels_mean
        # predict_scores = torch.cat([predict_scores, predict_final_scores_mean.unsqueeze(0)], dim=0)

        if training:
            total_aug_clf_loss = self.bce_loss(agg_out, groundTruth_labels.unsqueeze(-2).repeat(1, 3, 1))
            shuffle_sample_idx = torch.zeros(self.num_classes, total_aug.shape[1], total_aug.shape[0], dtype=torch.long)
            for l in range(self.num_classes):
                for m in range(total_aug.shape[1]):
                    one_idx = np.random.permutation(total_aug.shape[0])
                    shuffle_sample_idx[l][m] += one_idx
            shuffle_sample_idx = shuffle_sample_idx.permute(2, 1, 0)

            shuffle_modality_idx = torch.zeros(self.num_classes, total_aug.shape[0], total_aug.shape[1],
                                               dtype=torch.long)
            for l in range(self.num_classes):
                for s in range(total_aug.shape[0]):
                    one_idx = np.random.permutation(total_aug.shape[1])
                    shuffle_modality_idx[l][s] += one_idx
            shuffle_modality_idx = shuffle_modality_idx.permute(1, 2, 0)

            label_idx = torch.zeros(total_aug.shape[0], total_aug.shape[1], self.num_classes) + torch.tensor(
                list(range(self.num_classes)))
            label_idx = label_idx.to(torch.long)
            shuffle_total_aug = total_aug[shuffle_sample_idx, shuffle_modality_idx, label_idx]
            shuffle_aug_out = self.agg(shuffle_total_aug.reshape(total_aug.shape[0], total_aug.shape[1], -1))
            shuffle_gt_labels = groundTruth_labels.unsqueeze(-2).repeat(1, 3, 1)[shuffle_sample_idx, shuffle_modality_idx, label_idx]
            shuffle_aug_clf_loss = self.bce_loss(shuffle_aug_out, shuffle_gt_labels)

        if training:
            all_loss = 0
            clf_loss = self.bce_loss(clf_out_1, groundTruth_labels) * self.task_config.lsr_clf_weight
            clf_loss += self.bce_loss(clf_out_3, groundTruth_labels) * self.task_config.aug_clf_weight
            clf_loss += self.bce_loss(clf_out_4, groundTruth_labels)
            all_loss += clf_loss

            all_loss += cl_loss * self.task_config.cl_weight

            if self.mask_missing_mse:
                # Per-modality mean over observed targets, then sum T/V/A means.
                # Synthetic alpha/beta stay trainable through classification and CL.
                targets = (text_lsr, visual_lsr, audio_lsr)
                observed_tva = available[:, [0, 2, 1]]
                aug_mse_loss = observed_reconstruction_loss(
                    (text_aug, visual_aug, audio_aug), targets, observed_tva)
                beta_mse_loss = observed_reconstruction_loss(
                    (text_beta, visual_beta, audio_beta), targets, observed_tva)
                recon_mse_loss = observed_reconstruction_loss(
                    (recon_text, recon_visual, recon_audio), targets, observed_tva)
            else:
                aug_mse_loss = self.mse_loss(text_aug, text_lsr) + self.mse_loss(visual_aug, visual_lsr)\
                               + self.mse_loss(audio_aug, audio_lsr)
                beta_mse_loss = self.mse_loss(text_beta, text_lsr) + self.mse_loss(visual_beta, visual_lsr)\
                                + self.mse_loss(audio_beta, audio_lsr)
                recon_mse_loss = self.mse_loss(recon_text, text_lsr) + self.mse_loss(recon_visual, visual_lsr) \
                                 + self.mse_loss(recon_audio, audio_lsr)
            if self.alpha_generator_mode != 'none':
                original_alpha_mse = aug_mse_loss
                if not bool(available.all()):
                    aug_mse_loss = observed_alpha_mse_legacy_scale(
                        (text_aug, audio_aug, visual_aug), (text_lsr, audio_lsr, visual_lsr), available)
                generation_bce = missing_alpha_bce(
                    (text_clf_out_3, audio_clf_out_3, visual_clf_out_3), groundTruth_labels, available)
                self.last_missing_metrics.update(alpha_original_mse=float(original_alpha_mse.detach()),
                    alpha_missing_pairs=int((~available).sum()),
                    alpha_missing_bce=float(generation_bce.detach()),
                    alpha_missing_bce_weighted=float((self.alpha_generation_weight * generation_bce).detach()))
            if self.alpha_supervision != 'none':
                if self.alpha_supervision in ('distill', 'add') and not bool(available.all()) and alpha_reference is None:
                    raise ValueError('Missing E1 teacher alpha reference for missing samples')
                observed_alpha, missing_alpha, reference_cosine = alpha_supervision_losses(
                    (text_aug, audio_aug, visual_aug), (text_lsr, audio_lsr, visual_lsr), available,
                    alpha_reference if self.alpha_supervision in ('distill', 'add') else None)
                original_alpha_mse = aug_mse_loss
                if self.alpha_supervision != 'add':
                    aug_mse_loss = observed_alpha + self.alpha_distill_weight * missing_alpha
                # add preserves original alpha MSE over ALL samples, including
                # its original batch normalization. KD is an extra total-loss term.
                self.last_missing_metrics.update(
                    alpha_original_mse=float(original_alpha_mse.detach()),
                    alpha_observed_mse=float(observed_alpha.detach()),
                    alpha_distill_mse=float(missing_alpha.detach()),
                    alpha_distill_weighted=float((self.alpha_distill_weight * missing_alpha).detach()),
                    alpha_missing_cosine=float(reference_cosine))
            self.last_missing_metrics.update(
                recon_mse=float(recon_mse_loss.detach()),
                alpha_mse=float(aug_mse_loss.detach()),
                beta_mse=float(beta_mse_loss.detach()))
            all_loss += recon_mse_loss * self.task_config.recon_mse_weight\
                        + aug_mse_loss * self.task_config.aug_mse_weight + beta_mse_loss * self.task_config.beta_mse_weight

            if self.alpha_generator_mode != 'none':
                all_loss += self.alpha_generation_weight * generation_bce

            if self.alpha_supervision == 'add':
                # L_add = L_original_C0 + lambda * L_KD; independent of aug_mse_weight.
                all_loss += self.alpha_distill_weight * missing_alpha

            all_loss += total_aug_clf_loss * self.task_config.total_aug_clf_weight
            all_loss += shuffle_aug_clf_loss * self.task_config.shuffle_aug_clf_weight
            return all_loss, predict_labels, groundTruth_labels, predict_scores
        else:

            return predict_labels, groundTruth_labels, predict_scores


