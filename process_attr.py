import numpy as np
from dataset_metadata import (
    get_dataset_metadata,
    privacy_feature_mask,
    resolve_label_indices,
    resolve_privacy_indices,
    uses_link_prediction_utility,
)


def labels_to_one_hot(label_values, zero_is_valid_label=False):
    label_values = np.asarray(label_values)

    if zero_is_valid_label:
        unique_values = np.unique(label_values)
        value_to_index = {value: index for index, value in enumerate(unique_values)}
        encoded = np.zeros((label_values.shape[0], len(unique_values)), dtype=np.float32)
        for row_index, value in enumerate(label_values):
            encoded[row_index, value_to_index[value]] = 1.0
        return encoded

    encoded = np.eye(len(np.unique(label_values)))[label_values.astype(int) - 1]
    return encoded[:, 1:]


def get_attr_list(dataset, labels, features_mat):
    metadata = get_dataset_metadata(dataset)
    utility_index, _ = resolve_label_indices(metadata, labels)
    privacy_indices = resolve_privacy_indices(metadata, labels)
    zero_is_valid_label = metadata.get('zero_is_valid_label', False)

    if uses_link_prediction_utility(metadata):
        attr_labels = None
        utility_dim = 0
    else:
        attr_labels = labels_to_one_hot(labels[:, utility_index], zero_is_valid_label=zero_is_valid_label)
        utility_dim = attr_labels.shape[1]

    privacy_labels = [
        labels_to_one_hot(labels[:, privacy_index], zero_is_valid_label=zero_is_valid_label)
        for privacy_index in privacy_indices
    ]
    privacy_dims = [privacy_label.shape[1] for privacy_label in privacy_labels]

    attr_labels_list = [attr_labels, privacy_labels]
    dim_attr = [utility_dim, privacy_dims]

    keep_mask = np.array(privacy_feature_mask(metadata, features_mat.shape[1]), dtype=bool)
    features_rm_privacy = features_mat[:, keep_mask]

    return attr_labels_list, dim_attr, features_rm_privacy
