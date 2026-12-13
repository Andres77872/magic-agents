"""Validate the list of same-scope targets on a Hook."""


def hook_target_ids(data):
    if 'target_node_id' in data:
        raise ValueError('Hook targets must use target_node_ids')
    targets = data.get('target_node_ids', [])
    if (type(targets) is not list or len(targets) > 128
            or any(type(value) is not str or not value.strip() or len(value) > 256 for value in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError('Hook target_node_ids must contain unique non-empty node identities')
    return tuple(targets)
