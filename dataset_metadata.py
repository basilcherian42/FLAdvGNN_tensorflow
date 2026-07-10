import json
import os


STATIC_DATASET_METADATA = {
    'yale': {
        'utility_label_index': 0,
        'privacy_label_index': -1,
        'privacy_feature_slice': [-6, None],
    },
    'rochester': {
        'utility_label_index': -1,
        'privacy_label_index': 1,
        'privacy_feature_indices': [6, 7],
    },
    'movielens': {
        'privacy_label_index': 0,
        'privacy_label_indices': [0, 1, 2],
        'privacy_feature_indices': [],
        'zero_is_valid_label': True,
        'use_link_prediction_utility': True,
        'privacy_label_name': 'gender',
        'privacy_label_names': ['gender', 'age', 'occupation'],
    },
}


def _normalize_index(index, size):
    return size + index if index < 0 else index


def get_dataset_metadata(dataset):
    meta_path = os.path.join('data', '{}_meta.json'.format(dataset))
    metadata = dict(STATIC_DATASET_METADATA.get(dataset, {}))

    if os.path.exists(meta_path):
        with open(meta_path, 'r') as handle:
            metadata.update(json.load(handle))
        return metadata

    if metadata:
        return metadata

    raise ValueError('No metadata found for dataset {}'.format(dataset))


def resolve_label_indices(metadata, labels):
    utility_index = metadata.get('utility_label_index')
    if utility_index is not None:
        utility_index = _normalize_index(utility_index, labels.shape[1])
    privacy_index = _normalize_index(metadata['privacy_label_index'], labels.shape[1])
    return utility_index, privacy_index


def resolve_privacy_indices(metadata, labels):
    if 'privacy_label_indices' in metadata:
        return [_normalize_index(index, labels.shape[1]) for index in metadata['privacy_label_indices']]

    _, privacy_index = resolve_label_indices(metadata, labels)
    return [privacy_index]


def uses_link_prediction_utility(metadata):
    return metadata.get('use_link_prediction_utility', False)


def privacy_feature_mask(metadata, num_features):
    keep_mask = [True] * num_features

    if 'privacy_feature_indices' in metadata:
        for index in metadata['privacy_feature_indices']:
            normalized = _normalize_index(index, num_features)
            keep_mask[normalized] = False
        return keep_mask

    if 'privacy_feature_slice' not in metadata:
        return keep_mask

    start, end = metadata['privacy_feature_slice']
    start = _normalize_index(start, num_features)
    end = num_features if end is None else _normalize_index(end, num_features)

    for index in range(start, end):
        keep_mask[index] = False

    return keep_mask
