from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

import json
import torch
import numpy as np
import random
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import time
import argparse     
from models.models import *
from models.models_with_label_fusion import CARAT as LabelFusionCARAT
from models.optimization import BertAdam
from utils.eval import get_metrics
from torch.utils.data import DataLoader

from utils.alpha_teacher import load_alpha_teacher, complete_alpha_reference
from utils.random_missing import zero_random_modality, rm_pattern_probabilities
from utils.rm_schedule import conditional_rm_probabilities
from util import get_logger
from dataloaders.cmu_dataloader import AlignedMoseiDataset, UnAlignedMoseiDataset



def build_carat(args, state_dict=None):
    model_class = LabelFusionCARAT if args.use_label_fusion else CARAT
    return model_class.from_pretrained(
        args.text_model, args.visual_model, args.audio_model,
        state_dict=state_dict, task_config=args)

global logger
def get_args(description='Multi-modal Multi-label Emotion Recognition'):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--use_label_fusion", action="store_true")
    parser.add_argument('--alpha_generator', choices=['none', 'control', 'cross_attention'], default='none',
                        help='G0=none; G1=control with matched alpha loss; G2=cross_attention generator')
    parser.add_argument('--alpha_generation_weight', type=float, default=.1)
    parser.add_argument('--alpha_generator_width', type=int, default=128)
    parser.add_argument('--alpha_generator_heads', type=int, default=4)
    parser.add_argument('--alpha_supervision', choices=['none', 'mask', 'distill', 'add'], default='none',
                        help='none=E0; mask=E1-M; distill=E1; add=E1-add (keep all original losses)')
    parser.add_argument('--alpha_teacher_checkpoint', default=None)
    parser.add_argument('--alpha_distill_weight', type=float, default=.3)
    parser.add_argument("--beta_gate", action="store_true", help="C2 minimal missing-aware beta source gates")
    parser.add_argument("--conditional_proto", action="store_true", help="C1 observed-source prototype queries")
    parser.add_argument('--rm_prob', type=float, default=0.0)
    parser.add_argument('--double_missing_prob', type=float, default=0.0,
                        help='H1: probability of dropping two modalities conditional on RM; survivors uniform T/A/V. Zero preserves legacy RM.')
    parser.add_argument('--rm_modality_probs', type=float, nargs=3, default=None,
                        metavar=('P_T', 'P_A', 'P_V'))
    parser.add_argument('--rm_seed', type=int, default=None)
    parser.add_argument('--rm_schedule', choices=['fixed', 'linear'], default='fixed')
    parser.add_argument('--rm_start_probs', type=float, nargs=3, default=None, metavar=('P_T', 'P_A', 'P_V'))
    parser.add_argument('--rm_end_probs', type=float, nargs=3, default=None, metavar=('P_T', 'P_A', 'P_V'))
    parser.add_argument('--missing_isolation', action='store_true',
                        help='C0-S: isolate prototypes/CL and mask unavailable reconstruction targets.')
    parser.add_argument('--isolate_prototypes', action='store_true')
    parser.add_argument('--isolate_queue', action='store_true')
    parser.add_argument('--mask_missing_mse', action='store_true')
    parser.add_argument("--do_train", action='store_true', help="Whether to run training.") 
    parser.add_argument("--do_test", action='store_true', help="whether to run test")
    parser.add_argument("--aligned", action='store_true', help="whether train align of unalign dataset")
    parser.add_argument("--data_path", default='./data/train_valid_test.pt', type=str, help='cmu_mosei data_path')
    parser.add_argument("--output_dir", default='./model_saved/', type=str,
                            help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument('--num_thread_reader', type=int, default=0, help='')
    parser.add_argument('--lr', type=float, default=0.0001, help='initial learning rate')
    parser.add_argument('--epochs', type=int, default=20, help='upper epoch limit') 
    parser.add_argument('--unaligned_data_path', type=str, default='/data/mosei_senti_data_noalign.pkl', help='load unaligned dataset')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size')
    parser.add_argument('--lr_decay', type=float, default=0.9, help='Learning rate exp epoch decay') 
    parser.add_argument('--n_display', type=int, default=10, help='Information display frequence')
    parser.add_argument('--text_dim', type=int, default=300, help='text_feature_dimension') 
    parser.add_argument('--video_dim', type=int, default=35, help='video feature dimension')
    parser.add_argument('--audio_dim', type=int, default=74, help='audio_feature_dimension') 
    parser.add_argument('--seed', type=int, default=1, help='random seed')
    parser.add_argument('--id', type=int, default=0, help='random seed')
    parser.add_argument("--text_model", default="configs", type=str, required=False, help="text module")
    parser.add_argument("--visual_model", default="configs", type=str, required=False, help="Visual module")
    parser.add_argument("--audio_model", default="configs", type=str, required=False, help="Audio module")
    parser.add_argument("--warmup_proportion", default=0.1, type=float,
                        help="Proportion of training to perform linear learning rate warmup for. E.g., 0.1 = 10%% of training.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument('--n_gpu', type=int, default=1, help="Changed in the execute process.")
    parser.add_argument("--world_size", default=0, type=int, help="distribted training")
    parser.add_argument("--local_rank", default=0, type=int, help="distribted training") 
    parser.add_argument('--coef_lr', type=float, default=0.1, help='coefficient for bert branch.')
    parser.add_argument('--text_num_hidden_layers', type=int, default=6, help="Layer NO. of visual.")
    parser.add_argument('--visual_num_hidden_layers', type=int, default=3, help="Layer NO. of visual.")
    parser.add_argument('--audio_num_hidden_layers', type=int, default=3, help="Layer No. of audio")
    parser.add_argument("--num_classes", default=6, type=int, required=False)
    parser.add_argument("--hidden_size",type=int, default=256)
    parser.add_argument("--proj_size", type=int, default=64)
    parser.add_argument('--gpu_id', default='0', type=str)
    parser.add_argument('--proto_m', default=0.99, type=float,
                        help='momentum for computing the momving average of prototypes')
    parser.add_argument('--lsr_clf_weight', type=float, default=1.0)
    parser.add_argument('--recon_clf_weight', type=float, default=1.0)
    parser.add_argument('--aug_clf_weight', type=float, default=1.0)
    parser.add_argument('--cl_weight', type=float, default=1.0)
    parser.add_argument('--aug_mse_weight', type=float, default=1.0)
    parser.add_argument('--beta_mse_weight', type=float, default=1.0)
    parser.add_argument('--recon_mse_weight', type=float, default=1.0)
    parser.add_argument('--lsr_vae_weight', type=float, default=1.0)
    parser.add_argument('--total_aug_clf_weight', type=float, default=1.0)
    parser.add_argument('--shuffle_aug_clf_weight', type=float, default=1.0)
    parser.add_argument('--moco_queue', type=int, default=8192)
    parser.add_argument('--binary_threshold', type=float, default=0.35)
    parser.add_argument('--unaligned_mask_same_length', action='store_true')



    args = parser.parse_args()
    if not np.isfinite(args.rm_prob) or not 0 <= args.rm_prob <= 1:
        parser.error('rm_prob must be finite and in [0, 1].')
    if not np.isfinite(args.double_missing_prob) or not 0 <= args.double_missing_prob <= 1:
        parser.error('double_missing_prob must be finite and in [0, 1].')
    if args.double_missing_prob > 0:
        if args.do_train and args.rm_prob == 0:
            parser.error('H1 training requires rm_prob > 0.')
        if args.rm_schedule != 'fixed' or args.rm_start_probs is not None or args.rm_end_probs is not None:
            parser.error('Minimal H1 uses fixed RM; do not combine it with a dynamic schedule.')
        if args.alpha_generator != 'none' or args.alpha_supervision != 'none' or args.alpha_teacher_checkpoint or any((
                args.use_label_fusion, args.conditional_proto, args.beta_gate, args.missing_isolation,
                args.isolate_prototypes, args.isolate_queue, args.mask_missing_mse)):
            parser.error('Minimal H1 excludes G/E1, teacher, C1/C2, label fusion and isolation switches.')
    if args.rm_modality_probs is not None:
        probs = np.asarray(args.rm_modality_probs)
        if not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(probs.sum(), 1., rtol=0, atol=1e-8):
            parser.error('rm_modality_probs must be nonnegative finite T/A/V values summing to 1.')
    if args.rm_seed is None:
        args.rm_seed = args.seed + 1000000
    if args.rm_seed < 0:
        parser.error('rm_seed must be nonnegative.')
    if args.use_label_fusion and any((args.beta_gate, args.conditional_proto, args.missing_isolation, args.isolate_prototypes,
                                    args.isolate_queue, args.mask_missing_mse)):
        parser.error('C0-S excludes the legacy static label fusion model.')
    try:
        conditional_rm_probabilities(0, args.epochs, args.rm_schedule,
            args.rm_modality_probs, args.rm_start_probs, args.rm_end_probs)
    except ValueError as error:
        parser.error(str(error))
    if args.rm_schedule != 'fixed' and args.rm_prob == 0:
        parser.error('Dynamic RM schedule requires rm_prob >0.')
    if not np.isfinite(args.alpha_distill_weight) or args.alpha_distill_weight < 0:
        parser.error('alpha_distill_weight must be finite and nonnegative')
    if args.alpha_supervision != 'none':
        if any((args.use_label_fusion, args.conditional_proto, args.beta_gate, args.missing_isolation,
                args.isolate_prototypes, args.isolate_queue, args.mask_missing_mse)):
            parser.error('E1 excludes C1/C2/fusion/C0-S isolation switches')
        if args.rm_schedule != 'fixed' or (args.do_train and args.rm_prob == 0):
            parser.error('E1 training uses fixed RM with rm_prob > 0')
    if args.alpha_supervision in ('distill', 'add'):
        if args.alpha_distill_weight <= 0:
            parser.error('Teacher weight must be positive; use none for E0 or mask for E1-M')
        if args.do_train and (not args.alpha_teacher_checkpoint or not os.path.isfile(args.alpha_teacher_checkpoint)):
            parser.error('E1 training requires an existing alpha_teacher_checkpoint')
    elif args.alpha_teacher_checkpoint:
        parser.error('Teacher checkpoint requires alpha_supervision=distill or add')
    if not np.isfinite(args.alpha_generation_weight) or args.alpha_generation_weight < 0:
        parser.error('alpha_generation_weight must be finite and nonnegative')
    if args.alpha_generator != 'none':
        if args.alpha_supervision != 'none' or args.alpha_teacher_checkpoint or any((
                args.use_label_fusion, args.conditional_proto, args.beta_gate, args.missing_isolation,
                args.isolate_prototypes, args.isolate_queue, args.mask_missing_mse)):
            parser.error('G1/G2 exclude E1, teacher, C1/C2, fusion and isolation switches')
        if args.rm_schedule != 'fixed' or (args.do_train and args.rm_prob == 0):
            parser.error('G1/G2 training requires fixed RM with rm_prob > 0')
        if args.alpha_generation_weight <= 0:
            parser.error('G1/G2 require positive missing-branch BCE weight')
        if args.alpha_generator == 'cross_attention' and (args.alpha_generator_width < 2 or
                args.alpha_generator_width % 2 or args.alpha_generator_heads < 1 or
                args.alpha_generator_width % args.alpha_generator_heads):
            parser.error('Generator width must be even and divisible by a positive head count')
    # Check paramenters
    if args.gradient_accumulation_steps < 1: 
        raise ValueError("Invalid gradient_accumulation_steps parameter: {}, should be >= 1".format(
            args.gradient_accumulation_steps))
    if not args.do_train and not args.do_test:
        raise ValueError("At least one of `do_train` or `do_test` must be True.")

    args.batch_size = int(args.batch_size / args.gradient_accumulation_steps)

    if args.aligned:
        output_path = os.path.join(args.output_dir, 'aligned')
    else:
        output_path = os.path.join(args.output_dir, 'unaligned')
        if args.unaligned_mask_same_length:
            output_path = os.path.join(output_path, 'same_length')
        else:
            output_path = os.path.join(output_path, 'not_same_length')
    output_path = os.path.join(output_path, 'carat_sd{}_t{}_id{}'.format(args.seed, args.binary_threshold, args.id))
    args.output_dir = output_path
    return args


def set_seed_logger(args): 
    global logger
    # predefining random initial seeds
    random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True  
    torch.cuda.set_device(args.local_rank) 
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
    logger = get_logger(os.path.join(args.output_dir, "log.txt"))
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    return args


def init_device(args, local_rank):
    global logger
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu", local_rank)
    n_gpu = 1
    logger.info("device: {} n_gpu: {}".format(device, n_gpu))
    args.n_gpu = n_gpu
    if args.batch_size % args.n_gpu != 0: 
        raise ValueError("Invalid batch_size/batch_size_val and n_gpu parameter: {}%{} and {}%{}, should be == 0".format(
            args.batch_size, args.n_gpu, args.batch_size_val, args.n_gpu))
    return device, n_gpu


def prep_optimizer(args, model, num_train_optimization_steps):
    if hasattr(model, 'module'):
        model = model.module
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
    no_decay_param_tp = [(n, p) for n, p in param_optimizer if not any(nd in n for nd in no_decay)]
    decay_param_tp = [(n, p) for n, p in param_optimizer if any(nd in n for nd in no_decay)]
    no_decay_bert_param_tp = [(n, p) for n, p in no_decay_param_tp if "audio." in n]
    no_decay_nobert_param_tp = [(n, p) for n, p in no_decay_param_tp if "audio." not in n]
    decay_bert_param_tp = [(n, p) for n, p in decay_param_tp if "audio." in n]
    decay_nobert_param_tp = [(n, p) for n, p in decay_param_tp if "audio." not in n]
    optimizer_grouped_parameters = [
        {'params': [p for n, p in no_decay_bert_param_tp], 'weight_decay': 0.01, 'lr': args.lr * 1.0},
        {'params': [p for n, p in no_decay_nobert_param_tp], 'weight_decay': 0.01},
        {'params': [p for n, p in decay_bert_param_tp], 'weight_decay': 0.0, 'lr': args.lr * 1.0},
        {'params': [p for n, p in decay_nobert_param_tp], 'weight_decay': 0.0}
    ]
    scheduler = None
    optimizer = BertAdam(optimizer_grouped_parameters, lr=args.lr, warmup=args.warmup_proportion,
                         schedule='warmup_linear', t_total=num_train_optimization_steps, weight_decay=0.01,
                         max_grad_norm=1.0)
    return optimizer, scheduler, model

def prep_dataloader(args):
    Dataset = AlignedMoseiDataset if args.aligned else UnAlignedMoseiDataset
    train_dataset = Dataset(
        args.data_path,
        'train',
        args
    )
    val_dataset = Dataset(
        args.data_path,
        'valid',
        args
    )
    test_dataset = Dataset(
        args.data_path,
        'test',
         args
    )
    label_input, label_mask = train_dataset._get_label_input()
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size // args.n_gpu,
        num_workers=args.num_thread_reader,
        pin_memory=False,
        shuffle=True,
        drop_last=True
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size // args.n_gpu,
        num_workers=args.num_thread_reader,
        pin_memory=False,
        shuffle=True,
        drop_last=True   
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size // args.n_gpu,
        num_workers=args.num_thread_reader,
        pin_memory=False,
        shuffle=False,
        # drop_last=True
    )
    return train_dataloader, val_dataloader, test_dataloader, label_input, label_mask



def save_model(args, model, epoch):
    # Only save the model it-self
    model_to_save = model.module if hasattr(model, 'module') else model
    output_model_file = os.path.join(
        args.output_dir, "pytorch_model_{}.bin.".format(epoch))
    torch.save(model_to_save.state_dict(), output_model_file)
    logger.info("Model saved to %s", output_model_file)
    return output_model_file

def load_model(args, n_gpu, device, model_file=None):
    if os.path.exists(model_file):
        model_state_dict = torch.load(model_file, map_location='cpu')
        if args.local_rank == 0:
            logger.info("Model loaded from %s", model_file)
        model = build_carat(args, state_dict=model_state_dict)
        model.to(device)
    else:
        model = None
    return model

def train_epoch(epoch, args, model, train_dataloader, device, n_gpu, optimizer, scheduler, global_step, local_rank=0, label_input=None, label_mask=None, alpha_teacher=None):
    global logger
    model.train()
    log_step = args.n_display
    total_loss = 0
    total_pred = []
    total_true_label = []
    total_pred_scores = []

    rm_rng = np.random.default_rng(np.random.SeedSequence([args.rm_seed, epoch])) if args.rm_prob else None
    conditional_probs = conditional_rm_probabilities(
        epoch, args.epochs, getattr(args, 'rm_schedule', 'fixed'), args.rm_modality_probs,
        getattr(args, 'rm_start_probs', None), getattr(args, 'rm_end_probs', None))
    double_missing_prob = getattr(args, 'double_missing_prob', 0.0)
    expected_patterns = rm_pattern_probabilities(args.rm_prob, conditional_probs, double_missing_prob)
    logger.info('RM schedule epoch %d/%d: mode=%s sample_missing_p=%s single_drop_conditional_TAV=%s double_missing_conditional_p=%s expected_patterns=%s',
                epoch + 1, args.epochs, getattr(args, 'rm_schedule', 'fixed'),
                args.rm_prob, conditional_probs, double_missing_prob, json.dumps(expected_patterns))
    missing_counts = np.zeros(3, dtype=np.int64)
    # Binary codes use public T/A/V order; code 0 (no observed modality) is invalid.
    pattern_counts = np.zeros(8, dtype=np.int64)
    missing_metric_sums = {}
    for step, batch in enumerate(train_dataloader):
        if n_gpu == 1:
            # multi-gpu does scattering it-self
            batch = tuple(t.to(device=device, non_blocking=True) for t in batch)

        pairs_text, pairs_mask, video, video_mask, audio, audio_mask, ground_label = batch
        # Original tensors are preserved: zero_random_modality creates new tensors.
        full_inputs = (pairs_text, pairs_mask, video, video_mask, audio, audio_mask)
        available = None
        if rm_rng is not None:
            pairs_text, audio, video, available = zero_random_modality(
                pairs_text, audio, video, args.rm_prob, rm_rng, conditional_probs,
                double_missing_prob=double_missing_prob)
            missing_counts += (~available).sum(0)
            codes = available @ np.array([4, 2, 1], dtype=np.int64)
            if (codes == 0).any():
                raise ValueError('RM must retain at least one modality per sample.')
            pattern_counts += np.bincount(codes, minlength=8)
        else:
            pattern_counts[7] += pairs_text.shape[0]
        model_kwargs = {} if args.use_label_fusion else {'modality_available': available}
        if getattr(args, 'alpha_supervision', 'none') in ('distill', 'add') and available is not None and not available.all():
            if alpha_teacher is None:
                raise ValueError('E1 train_epoch requires alpha_teacher')
            model_kwargs['alpha_reference'] = complete_alpha_reference(
                alpha_teacher, full_inputs, label_input, label_mask)
        model_loss, batch_pred, true_label, pred_scores = model(
            pairs_text, pairs_mask, video, video_mask, audio, audio_mask,
            label_input, label_mask, groundTruth_labels=ground_label, training=True,
            **model_kwargs)
        if not args.use_label_fusion:
            for name, value in model.last_missing_metrics.items():
                if name != 'observed_TAV':
                    missing_metric_sums[name] = missing_metric_sums.get(name, 0.0) + value
        if n_gpu > 1:
            model_loss = model_loss.mean()  # mean() to average on multi-gpu.
        if args.gradient_accumulation_steps > 1:
            model_loss = model_loss / args.gradient_accumulation_steps
        model_loss.backward()
        total_loss += float(model_loss)
        total_pred.append(batch_pred.detach())
        total_true_label.append(true_label.detach())
        total_pred_scores.append(pred_scores.detach())
        if (step + 1) % args.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scheduler is not None:
                scheduler.step()  # Update learning rate schedule
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
            if global_step % log_step == 0 and local_rank == 0:
                logger.info("Epoch: %d/%d, Step: %d/%d, Lr: %s, loss: %f", epoch + 1,
                            args.epochs, step + 1,
                            len(train_dataloader),
                            "-".join([str('%.6f'%itm) for itm in sorted(list(set(optimizer.get_lr())))]),
                            float(model_loss))
    logger.info('RM epoch %d: missing_TAV=%s seed=%d p=%s conditional_TAV=%s',
                epoch + 1, missing_counts.tolist(), args.rm_seed, args.rm_prob,
                conditional_probs)
    observed_patterns = {name: int(pattern_counts[code]) for name, code in
                         [('TAV', 7), ('TA', 6), ('TV', 5), ('AV', 3), ('T', 4), ('A', 2), ('V', 1)]}
    observed_samples = int(pattern_counts.sum())
    logger.info('RM patterns epoch %d: counts=%s fractions=%s average_missing_modalities=%s',
                epoch + 1, json.dumps(observed_patterns),
                json.dumps({name: count / max(observed_samples, 1) for name, count in observed_patterns.items()}),
                float(missing_counts.sum()) / max(observed_samples, 1))
    if missing_metric_sums:
        logger.info('MissingPolicy epoch %d: %s', epoch + 1,
                    json.dumps({k: v / len(train_dataloader) for k, v in missing_metric_sums.items()}))
    total_loss = total_loss / len(train_dataloader)
    total_pred = torch.cat(total_pred, 0)
    total_true_label = torch.cat(total_true_label, 0)
    total_pred_scores = torch.cat(total_pred_scores, 0)
    return total_loss, total_pred, total_true_label, total_pred_scores


def eval_epoch(args, model, val_dataloader, device, n_gpu, label_input, label_mask):
    if hasattr(model, 'module'):
        model = model.module.to(device)
    else:
        model = model.to(device)
    model.eval()
    with torch.no_grad():
        total_pred = []
        total_true_label = []
        total_pred_scores = []
        for _, batch in enumerate(val_dataloader):
            batch = tuple(t.to(device) for t in batch)
            text, text_mask, video, video_mask, audio, audio_mask, groundTruth_labels = batch
            return_list = model(text, text_mask, video, video_mask, audio, audio_mask,
                                                        label_input, label_mask, groundTruth_labels=groundTruth_labels, training=False)
            batch_pred, true_label, pred_scores = return_list
            total_true_label.append(true_label.detach())
            total_pred.append(batch_pred.detach())
            total_pred_scores.append(pred_scores.detach())
        total_pred = torch.cat(total_pred, 0)
        total_true_label = torch.cat(total_true_label, 0)
        total_pred_scores = torch.cat(total_pred_scores, 0)
        return total_pred, total_true_label, total_pred_scores
           
def main():
    global logger
    args = get_args()
    args = set_seed_logger(args)
    device, n_gpu = init_device(args, args.local_rank)

    model = build_carat(args)
    model = model.to(device)

    if args.do_train:
        train_dataloader, val_dataloader, test_dataloader, label_input, label_mask = prep_dataloader(args)
        label_input = label_input.to(device)
        label_mask = label_mask.to(device)
        num_train_optimization_steps = (int(len(train_dataloader) + args.gradient_accumulation_steps - 1)
                                        / args.gradient_accumulation_steps) * args.epochs

        alpha_teacher = None
        if args.alpha_supervision in ('distill', 'add'):
            alpha_teacher, teacher_metadata = load_alpha_teacher(args, device, build_carat)
            with open(os.path.join(args.output_dir, 'alpha-teacher.json'), 'w') as handle:
                json.dump(teacher_metadata, handle, indent=2)
            logger.info('E1 frozen teacher: %s', json.dumps(teacher_metadata))
        optimizer, scheduler, model = prep_optimizer(args, model, num_train_optimization_steps)

        if args.local_rank == 0:
            logger.info("***** Running training *****")
            logger.info("  Num steps = %d", num_train_optimization_steps * args.gradient_accumulation_steps)

        best_score = 0.000
        best_output_model_file = None
        global_step = 0
        for epoch in range(args.epochs):
            total_loss, total_pred, total_label, total_pred_scores = train_epoch(epoch, args, model, train_dataloader, device, n_gpu, optimizer,
                                                scheduler, global_step, local_rank=args.local_rank, label_input=label_input, label_mask=label_mask, alpha_teacher=alpha_teacher)
            if args.local_rank == 0:
                logger.info("Epoch %d/%d Finished, Train Loss: %f.",
                            epoch + 1, args.epochs, total_loss)

            total_micro_f1, total_micro_precision, total_micro_recall, total_acc = get_metrics(total_label, total_pred)
            if args.local_rank == 0:
                logger.info(" res: f1 %f,\tp %f,\tr %f,\tacc %f.", total_micro_f1, total_micro_precision, total_micro_recall, total_acc)
            if args.local_rank == 0:
                logger.info("***** Running valing *****")
                val_pred, val_label, val_pred_scores = eval_epoch(args, model, val_dataloader, device, n_gpu,
                                                                  label_input, label_mask)
                val_micro_f1, val_micro_precision, val_micro_recall, val_acc = get_metrics(val_label, val_pred)
                comp_score = val_micro_f1
                logger.info(" res: f1 %f,\tp %f,\tr %f,\tacc %f.",
                            val_micro_f1, val_micro_precision, val_micro_recall, val_acc)
                output_model_file = save_model(args, model, epoch)
                if best_score <= comp_score:
                    best_score = comp_score
                    best_output_model_file = output_model_file
                logger.info("The best model is: {}, the f1 is: {:.4f}".format(best_output_model_file, best_score))
        if args.local_rank == 0:
            logger.info('***** Running testing *****')
            best_model = load_model(args, n_gpu, device, model_file=best_output_model_file)
            test_pred, test_label, test_pred_scores = eval_epoch(args, best_model, test_dataloader,
                                                                           device, n_gpu, label_input, label_mask)
            test_micro_f1, test_micro_precision, test_micro_recall, test_acc = get_metrics(test_label, test_pred)
            logger.info(" res: f1 %f,\tp %f,\tr %f,\tacc %f",
                        test_micro_f1, test_micro_precision, test_micro_recall, test_acc)

      
if __name__ == "__main__":
    main()



