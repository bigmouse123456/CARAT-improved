"""Explicit opt-in resource controls; normal priority and no throttling by default."""
import os


def add_runtime_arguments(parser, launcher=False):
    parser.add_argument('--active-fraction', type=float, default=None,
                        help='Explicitly enable GPU duty pacing (0 < fraction <= 1).')
    parser.add_argument('--memory-fraction', type=float, default=None,
                        help='Explicitly cap this worker CUDA allocator (0 < fraction <= 1).')
    if launcher:
        parser.add_argument('--resource-guard', action='store_true', default=None,
                            help='Explicitly enable shared GPU waiting/pause guards.')


def runtime_options(plan, args=None):
    options = dict(resource_guard=False, active_fraction=1.0, memory_fraction=None)
    options.update(plan.get('runtime', {}))
    if args is not None:
        for key in options:
            value = getattr(args, key, None)
            if value is not None:
                options[key] = value
    if not isinstance(options['resource_guard'], bool):
        raise ValueError('runtime.resource_guard must be boolean')
    for key in ('active_fraction', 'memory_fraction'):
        value = options[key]
        if value is None and key == 'memory_fraction':
            continue
        if value is None or not 0 < float(value) <= 1:
            raise ValueError(f'Invalid {key}: {value}')
    return options


def worker_arguments(options):
    args = []
    if options['active_fraction'] != 1.0:
        args += ['--active-fraction', str(options['active_fraction'])]
    if options['memory_fraction'] is not None:
        args += ['--memory-fraction', str(options['memory_fraction'])]
    return args


def worker_environment(options, **updates):
    env = dict(os.environ, **updates)
    # An inherited legacy environment must not silently opt a new run into pacing.
    env.pop('CARAT_GPU_ACTIVE_FRACTION', None)
    if options['active_fraction'] != 1.0:
        env['CARAT_GPU_ACTIVE_FRACTION'] = str(options['active_fraction'])
    return env


def configure_worker(options, device):
    os.environ.pop('CARAT_GPU_ACTIVE_FRACTION', None)
    if options['active_fraction'] != 1.0:
        os.environ['CARAT_GPU_ACTIVE_FRACTION'] = str(options['active_fraction'])
    if device.type == 'cuda' and options['memory_fraction'] is not None:
        import torch
        torch.cuda.set_per_process_memory_fraction(options['memory_fraction'], device)
