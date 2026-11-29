"""Validation policy shared by future launchers; no model/data work on import."""
AUTHOR = 'author_shuffle_drop_last'
FULL = 'full_validation'
POLICIES = (AUTHOR, FULL)


def apply_validation_policy(command, policy=AUTHOR):
    if policy not in POLICIES:
        raise ValueError('Unknown validation policy: ' + str(policy))
    command = [arg for arg in command if arg != '--full_validation'
               and not arg.startswith('--full_validation=')]
    if policy == FULL:
        command.append('--full_validation')
    return command


def command_policy(command):
    if any(arg.startswith('--full_validation=') for arg in command):
        raise ValueError('--full_validation is a boolean flag, not a key=value option')
    return FULL if '--full_validation' in command else AUTHOR


def policy_description(policy):
    if policy == AUTHOR:
        return '作者验证协议：每轮随机打乱，drop_last=True，按当轮验证 micro-F1 选模'
    if policy == FULL:
        return '完整验证集：不打乱，drop_last=False，按完整验证 micro-F1 选模'
    raise ValueError('Unknown validation policy: ' + str(policy))


def record_policy(record, expected=None):
    policy = command_policy(record['command'])
    if 'full_validation' in record and bool(record['full_validation']) != (policy == FULL):
        raise ValueError('Recorded validation flag disagrees with the training command')
    if record.get('validation_protocol', policy) != policy:
        raise ValueError('Recorded validation protocol disagrees with the training command')
    if expected is not None and policy != expected:
        raise ValueError('Validation protocol mismatch: reference is ' + policy +
                         ', requested ' + expected + '. Train a matched baseline first; do not reuse this reference.')
    return policy


def metadata(command):
    policy = command_policy(command)
    return dict(validation_protocol=policy, full_validation=policy == FULL,
                checkpoint_selection=policy_description(policy))
