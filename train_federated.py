#!/usr/bin/env python
# coding: utf-8

from __future__ import division
from __future__ import print_function

import os

import numpy as np
import scipy.sparse as sp
import tensorflow.compat.v1 as tf

from constructor import get_model, get_optimizer, get_placeholder, update
from input_data import load_data
from meansuring import get_score
from preprocessing import preprocess_graph, sparse_to_tuple
from process_attr import get_attr_list


def del_all_flags(flag_values):
    flags_dict = flag_values._flags()
    keys_list = [keys for keys in flags_dict]
    for keys in keys_list:
        flag_values.__delattr__(keys)


def print_scores(scores):
    if scores['utility_name'] == 'link_prediction':
        print('Utility Link ACC: ' + str(scores['utility_acc']) + '\n')
        print('Utility Link F1: ' + str(scores['utility_f1']) + '\n')
        print('Utility Link AUC: ' + str(scores['utility_auc']) + '\n')
        print('Utility Link AP: ' + str(scores['utility_ap']) + '\n')
    else:
        print('Utility Attr MLP ACC: ' + str(scores['utility_acc']) + '\n')
        print('Utility Attr MLP F1: ' + str(scores['utility_f1']) + '\n')

    if 'privacy_lr_acc' in scores:
        print('Privacy LR ACC: ' + str(scores['privacy_lr_acc']) + '\n')
        print('Privacy LR F1: ' + str(scores['privacy_lr_f1']) + '\n')
    print('Privacy MLP ACC: ' + str(scores['privacy_mlp_acc']) + '\n')
    print('Privacy MLP F1: ' + str(scores['privacy_mlp_f1']) + '\n')
    print('Privacy SVM ACC: ' + str(scores['privacy_svm_acc']) + '\n')
    print('Privacy SVM F1: ' + str(scores['privacy_svm_f1']) + '\n')
    for metric in scores.get('privacy_breakdown', []):
        if 'lr_acc' in metric:
            print(
                'Privacy {name} | LR ACC: {lr_acc} | LR F1: {lr_f1} | '
                'MLP ACC: {mlp_acc} | MLP F1: {mlp_f1} | '
                'SVM ACC: {svm_acc} | SVM F1: {svm_f1}\n'.format(**metric)
            )
        else:
            print(
                'Privacy {name} | MLP ACC: {mlp_acc} | MLP F1: {mlp_f1} | '
                'SVM ACC: {svm_acc} | SVM F1: {svm_f1}\n'.format(**metric)
            )


def get_monitor_value(scores):
    if scores['utility_name'] == 'link_prediction':
        return scores['utility_auc']
    return scores['utility_f1']


def build_client(name, placeholders, num_features, num_nodes, features_nonzero,
                 privacy_attr, dim_attr, pos_weight, norm, attr_labels_list):
    d_real, discriminator, ae_model = get_model(
        placeholders,
        num_features,
        num_nodes,
        features_nonzero,
        privacy_attr,
        dim_attr,
        name
    )
    opt = get_optimizer(
        ae_model,
        discriminator,
        placeholders,
        pos_weight,
        norm,
        d_real,
        num_nodes,
        attr_labels_list,
        name
    )
    return discriminator, ae_model, opt


def average_encoder_weights(client_encoder_weights):
    required_encoder_keys = ['e_dense_1_vars_weights', 'e_dense_2_vars_weights']
    optional_encoder_keys = ['dense_kernel', 'dense_bias', 'dense_1_kernel', 'dense_1_bias']
    shared_keys = sorted(set.intersection(*[set(client.keys()) for client in client_encoder_weights]))
    privacy_encoder_keys = [key for key in shared_keys if key.startswith('pri_den_')]

    averaged_weights = {}
    for key in required_encoder_keys + privacy_encoder_keys:
        averaged_weights[key] = np.mean(
            np.stack([client[key] for client in client_encoder_weights]),
            axis=0
        )

    for key in optional_encoder_keys:
        if all(key in client for client in client_encoder_weights):
            averaged_weights[key] = np.mean(
                np.stack([client[key] for client in client_encoder_weights]),
                axis=0
            )

    return averaged_weights


def average_discriminator_weights(client_disc_weights):
    averaged_weights = {}
    for key in [
        'dc_den1_weights',
        'dc_den1_bias',
        'dc_den2_weights',
        'dc_den2_bias',
        'dc_output_weights',
        'dc_output_bias',
    ]:
        averaged_weights[key] = np.mean(
            np.stack([client[key] for client in client_disc_weights]),
            axis=0
        )
    return averaged_weights


def clone_weights(weight_dict):
    return {key: np.copy(value) for key, value in weight_dict.items()}


def average_score_dicts(score_list):
    avg_scores = {'utility_name': score_list[0]['utility_name']}
    for key in [
        'utility_acc',
        'utility_f1',
        'utility_auc',
        'utility_ap',
        'privacy_lr_acc',
        'privacy_lr_f1',
        'privacy_mlp_acc',
        'privacy_mlp_f1',
        'privacy_svm_acc',
        'privacy_svm_f1',
    ]:
        if key in score_list[0]:
            avg_scores[key] = float(np.mean([scores[key] for scores in score_list]))

    breakdown = []
    for index, metric in enumerate(score_list[0].get('privacy_breakdown', [])):
        averaged_metric = {'name': metric['name']}
        for key in ['lr_acc', 'lr_f1', 'mlp_acc', 'mlp_f1', 'svm_acc', 'svm_f1']:
            if key in metric:
                averaged_metric[key] = float(
                    np.mean([scores['privacy_breakdown'][index][key] for scores in score_list])
                )
        breakdown.append(averaged_metric)
    avg_scores['privacy_breakdown'] = breakdown
    return avg_scores


def run_client_training(label, client_number, client_model, client_opt, client_discriminator,
                        sess, new_encoder_weights, new_disc_weights, adj_norm, adj_label,
                        features_tuple, placeholders, adj, dataset, adj_orig, val_edges,
                        val_edges_false):
    print(label + ' started!')
    client_model.update_weights2(sess, new_encoder_weights)
    client_discriminator.update_weights(sess, new_disc_weights)

    for epoch in range(10):
        emb, emb_long, avg_cost, attr_loss, pri_loss, link_loss = update(
            client_model,
            client_opt,
            sess,
            adj_norm,
            adj_label,
            features_tuple,
            placeholders,
            adj,
            client_number
        )

        if (epoch + 1) % 10 == 0:
            scores = get_score(dataset, adj_orig, val_edges, val_edges_false, emb)
            print(label + ' Validation:')
            print_scores(scores)

    return client_model.get_weights2(sess), client_discriminator.get_weights(sess)


def main():
    del_all_flags(tf.flags.FLAGS)
    flags = tf.app.flags
    flag_values = flags.FLAGS

    flags.DEFINE_string('f', '', 'Kernel')
    flags.DEFINE_string('dataset', 'movielens', 'Name of dateset')
    flags.DEFINE_float('learning_rate', 0.01, 'Initial learning rate.')
    flags.DEFINE_float('discriminator_learning_rate', 0.001, 'Initial learning rate.')
    flags.DEFINE_integer('hidden1', 128, 'Number of units in GCN layer 1.')
    flags.DEFINE_integer('hidden3', 32, 'Number of units in discriminator layer 1.')
    flags.DEFINE_integer('hidden4', 16, 'Number of units in discriminator layer 2.')
    flags.DEFINE_float('dropout', 0., 'Dropout rate (1 - keep probability).')
    flags.DEFINE_integer('adv_steps', 2, 'Privacy attacker updates per local step.')
    flags.DEFINE_float('pri_gender_weight', 1.0, 'Gender privacy-loss weight.')
    flags.DEFINE_float('pri_age_weight', 1.0, 'Age privacy-loss weight.')
    flags.DEFINE_float('pri_occ_weight', 0.5, 'Occupation privacy-loss weight.')
    flags.DEFINE_integer('early_stopping_patience', 3, 'Number of validation rounds to wait before stopping.')
    flags.DEFINE_float('early_stopping_min_delta', 1e-4, 'Minimum validation improvement to reset patience.')

    if flag_values.dataset == 'yale':
        flags.DEFINE_integer('epochs', 500, 'Number of iterations.')
        flags.DEFINE_integer('hidden2', 16, 'Number of units in GCN layer 2.')
        flags.DEFINE_integer('pri_weight', 2, 'weight of privacy')
        flags.DEFINE_integer('uti_attr_weight', 15, 'weight of utility_attr')
        flags.DEFINE_float('link_weight', 1, 'weight of privacy')
    elif flag_values.dataset == 'rochester':
        flags.DEFINE_integer('epochs', 2000, 'Number of iterations.')
        flags.DEFINE_integer('pri_weight', 10, 'weight of privacy')
        flags.DEFINE_integer('uti_attr_weight', 1, 'weight of utility_attr')
        flags.DEFINE_integer('hidden2', 8, 'Number of units in GCN layer 2.')
        flags.DEFINE_float('link_weight', 1, 'weight of privacy')
    elif flag_values.dataset.startswith('movielens'):
        flags.DEFINE_integer('epochs', 1000, 'Number of iterations.')
        flags.DEFINE_integer('hidden2', 16, 'Number of units in GCN layer 2.')
        flags.DEFINE_integer('pri_weight', 5, 'weight of privacy')
        flags.DEFINE_integer('uti_attr_weight', 1, 'weight of utility_attr')
        flags.DEFINE_float('link_weight', 1, 'weight of privacy')

    adj, features, adj_train, val_edges, val_edges_false, test_edges, test_edges_false, labels = load_data(
        flag_values.dataset
    )

    adj_orig = adj
    adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
    adj_orig.eliminate_zeros()

    adj = adj_train
    adj_norm = preprocess_graph(adj)
    features_mat = features.toarray()
    attr_labels_list, dim_attr, features_rm_privacy = get_attr_list(flag_values.dataset, labels, features_mat)

    features_lil = sp.lil_matrix(features_rm_privacy)
    features_tuple = sparse_to_tuple(features_lil.tocoo())
    num_nodes = adj.shape[0]
    features_sp = sparse_to_tuple(features_lil.tocoo())
    num_features = features_sp[2][1]
    features_nonzero = features_sp[1].shape[0]

    pos_weight = float(adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum()
    norm = 1
    adj_label = adj_train + sp.eye(adj_train.shape[0])
    adj_label = sparse_to_tuple(adj_label)

    try:
        sess.close()
    except Exception:
        pass

    tf.reset_default_graph()
    placeholders = get_placeholder(adj)

    sess = tf.Session()

    d_real, discriminator, ae_model = get_model(
        placeholders,
        num_features,
        num_nodes,
        features_nonzero,
        attr_labels_list[-1],
        dim_attr,
        'global'
    )
    opt = get_optimizer(
        ae_model,
        discriminator,
        placeholders,
        pos_weight,
        norm,
        d_real,
        num_nodes,
        attr_labels_list,
        'global'
    )

    client_specs = []
    for client_name in ['client1', 'client2', 'client3', 'client4', 'client5']:
        client_specs.append(
            build_client(
                client_name,
                placeholders,
                num_features,
                num_nodes,
                features_nonzero,
                attr_labels_list[-1],
                dim_attr,
                pos_weight,
                norm,
                attr_labels_list
            )
        )

    sess.run(tf.global_variables_initializer())

    new_encoder_weights = ae_model.get_weights2(sess)
    new_disc_weights = discriminator.get_weights(sess)
    best_val_score = None
    best_round = 0
    wait = 0
    best_encoder_weights = None
    best_disc_weights = None
    best_client_encoder_weights = None

    total_rounds = flag_values.epochs // 50

    for global_epoch in range(total_rounds):
        if global_epoch == 0:
            update(ae_model, opt, sess, adj_norm, adj_label, features_tuple, placeholders, adj, 0)

        print('Global epoch {}-{} started.'.format(global_epoch * 50 + 1, (global_epoch + 1) * 50))

        client_encoder_weights = []
        client_disc_weights = []

        for client_number, client_name, client_spec in zip(
            [1, 2, 3, 4, 5],
            ['Client1', 'Client2', 'Client3', 'Client4', 'Client5'],
            client_specs
        ):
            client_discriminator, client_ae_model, client_opt = client_spec
            encoder_weights, disc_weights = run_client_training(
                client_name,
                client_number,
                client_ae_model,
                client_opt,
                client_discriminator,
                sess,
                new_encoder_weights,
                new_disc_weights,
                adj_norm,
                adj_label,
                features_tuple,
                placeholders,
                adj,
                flag_values.dataset,
                adj_orig,
                val_edges,
                val_edges_false
            )
            client_encoder_weights.append(encoder_weights)
            client_disc_weights.append(disc_weights)

        new_encoder_weights = average_encoder_weights(client_encoder_weights)
        new_disc_weights = average_discriminator_weights(client_disc_weights)
        ae_model.update_weights2(sess, new_encoder_weights)
        discriminator.update_weights(sess, new_disc_weights)

        emb, emb_long = update(
            ae_model,
            opt,
            sess,
            adj_norm,
            adj_label,
            features_tuple,
            placeholders,
            adj,
            7
        )
        scores = get_score(flag_values.dataset, adj_orig, val_edges, val_edges_false, emb)
        monitor_value = get_monitor_value(scores)

        print('Global validation scores:\n')
        print_scores(scores)

        if best_val_score is None or monitor_value > best_val_score + flag_values.early_stopping_min_delta:
            best_val_score = monitor_value
            best_round = global_epoch + 1
            wait = 0
            best_encoder_weights = clone_weights(new_encoder_weights)
            best_disc_weights = clone_weights(new_disc_weights)
            best_client_encoder_weights = [clone_weights(weights) for weights in client_encoder_weights]
            print('Best validation checkpoint updated.\n')
        else:
            wait += 1
            print('No validation improvement. Patience: {}/{}\n'.format(
                wait, flag_values.early_stopping_patience
            ))
            if wait >= flag_values.early_stopping_patience:
                print('Early stopping triggered at round {}.\n'.format(global_epoch + 1))
                break

        print('Round {} completed. Global model updated.'.format(global_epoch + 1))

    if best_encoder_weights is not None:
        ae_model.update_weights2(sess, best_encoder_weights)
        discriminator.update_weights(sess, best_disc_weights)
        if best_client_encoder_weights is not None:
            for (_, client_model, _), client_weights in zip(client_specs, best_client_encoder_weights):
                client_model.update_weights2(sess, client_weights)
        print('Restored best validation round: {}.\n'.format(best_round))

    client_scores = []
    for client_name, client_model, client_opt in [
        ('Client 1', client_specs[0][1], client_specs[0][2]),
        ('Client 2', client_specs[1][1], client_specs[1][2]),
        ('Client 3', client_specs[2][1], client_specs[2][2]),
        ('Client 4', client_specs[3][1], client_specs[3][2]),
        ('Client 5', client_specs[4][1], client_specs[4][2]),
    ]:
        client_emb, client_emb_long = update(
            client_model,
            client_opt,
            sess,
            adj_norm,
            adj_label,
            features_tuple,
            placeholders,
            adj,
            7
        )
        scores = get_score(flag_values.dataset, adj_orig, test_edges, test_edges_false, client_emb)
        client_scores.append(scores)
        print(client_name + ' Final test scores:\n')
        print_scores(scores)

    emb, emb_long = update(
        ae_model,
        opt,
        sess,
        adj_norm,
        adj_label,
        features_tuple,
        placeholders,
        adj,
        7
    )
    global_scores = get_score(flag_values.dataset, adj_orig, test_edges, test_edges_false, emb)
    avg_decentr_scores = average_score_dicts(client_scores)

    print('Global Final test scores:\n')
    print_scores(global_scores)
    print('Avg.Decentr. Final test scores:\n')
    print_scores(avg_decentr_scores)

    os.makedirs('data', exist_ok=True)
    folder = 'data/' + flag_values.dataset + '_'
    np.save(folder + 'emb_federated.npy', emb)

    with open(folder + 'federated_results.txt', 'a') as handle:
        handle.write(str(global_scores['utility_acc']) + '\n')
        handle.write(str(global_scores['utility_f1']) + '\n')
        if 'utility_auc' in global_scores:
            handle.write(str(global_scores['utility_auc']) + '\n')
            handle.write(str(global_scores['utility_ap']) + '\n')
        if 'privacy_lr_acc' in global_scores:
            handle.write(str(global_scores['privacy_lr_acc']) + '\n')
            handle.write(str(global_scores['privacy_lr_f1']) + '\n')
        handle.write(str(global_scores['privacy_mlp_acc']) + '\n')
        handle.write(str(global_scores['privacy_mlp_f1']) + '\n')
        handle.write(str(global_scores['privacy_svm_acc']) + '\n')
        handle.write(str(global_scores['privacy_svm_f1']) + '\n')

    sess.close()


if __name__ == '__main__':
    main()
