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

# Train on CPU (hide GPU) due to memory constraints
os.environ['CUDA_VISIBLE_DEVICES'] = "0"


def del_all_flags(FLAGS):
    flags_dict = FLAGS._flags()
    keys_list = [keys for keys in flags_dict]
    for keys in keys_list:
        FLAGS.__delattr__(keys)


def print_scores(scores):
    if scores['utility_name'] == 'link_prediction':
        print('Utility Link ACC: ' + str(scores['utility_acc']) + '\n')
        print('Utility Link F1: ' + str(scores['utility_f1']) + '\n')
        print('Utility Link AUC: ' + str(scores['utility_auc']) + '\n')
        print('Utility Link AP: ' + str(scores['utility_ap']) + '\n')
    else:
        print('Utility Attr MLP ACC: ' + str(scores['utility_acc']) + '\n')
        print('Utility Attr MLP F1: ' + str(scores['utility_f1']) + '\n')

    print('Privacy LR ACC: ' + str(scores['privacy_lr_acc']) + '\n')
    print('Privacy LR F1: ' + str(scores['privacy_lr_f1']) + '\n')
    print('Privacy MLP ACC: ' + str(scores['privacy_mlp_acc']) + '\n')
    print('Privacy MLP F1: ' + str(scores['privacy_mlp_f1']) + '\n')
    print('Privacy SVM ACC: ' + str(scores['privacy_svm_acc']) + '\n')
    print('Privacy SVM F1: ' + str(scores['privacy_svm_f1']) + '\n')
    for metric in scores.get('privacy_breakdown', []):
        print(
            'Privacy {name} | LR ACC: {lr_acc} | LR F1: {lr_f1} | '
            'MLP ACC: {mlp_acc} | MLP F1: {mlp_f1} | '
            'SVM ACC: {svm_acc} | SVM F1: {svm_f1}\n'.format(**metric)
        )


def get_monitor_value(scores):
    if scores['utility_name'] == 'link_prediction':
        return scores['utility_auc']
    return scores['utility_f1']


del_all_flags(tf.flags.FLAGS)
flags = tf.app.flags
FLAGS = flags.FLAGS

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
flags.DEFINE_integer('eval_every', 100, 'Validate every N epochs.')
flags.DEFINE_integer('early_stopping_patience', 5, 'Number of validation checks to wait before stopping.')
flags.DEFINE_float('early_stopping_min_delta', 1e-4, 'Minimum validation improvement to reset patience.')

if FLAGS.dataset == 'yale':
    flags.DEFINE_integer('epochs', 500, 'Number of iterations.')
    flags.DEFINE_integer('hidden2', 16, 'Number of units in GCN layer 2.')
    flags.DEFINE_integer('pri_weight', 1, 'weight of privacy')
    flags.DEFINE_integer('uti_attr_weight', 10, 'weight of utility_attr')
    flags.DEFINE_float('link_weight', 1, 'weight of privacy')
elif FLAGS.dataset == 'rochester':
    flags.DEFINE_integer('epochs', 2000, 'Number of iterations.')
    flags.DEFINE_integer('pri_weight', 10, 'weight of privacy')
    flags.DEFINE_integer('uti_attr_weight', 1, 'weight of utility_attr')
    flags.DEFINE_integer('hidden2', 8, 'Number of units in GCN layer 2.')
    flags.DEFINE_float('link_weight', 1, 'weight of privacy')
elif FLAGS.dataset == 'movielens':
    flags.DEFINE_integer('epochs', 1000, 'Number of iterations.')
    flags.DEFINE_integer('hidden2', 16, 'Number of units in GCN layer 2.')
    flags.DEFINE_integer('pri_weight', 5, 'weight of privacy')
    flags.DEFINE_integer('uti_attr_weight', 1, 'weight of utility_attr')
    flags.DEFINE_float('link_weight', 1, 'weight of privacy')


adj, features, adj_train, val_edges, val_edges_false, test_edges, test_edges_false, labels = load_data(FLAGS.dataset)

adj_orig = adj
adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
adj_orig.eliminate_zeros()

adj = adj_train
adj_norm = preprocess_graph(adj)
features_mat = features.toarray()
attr_labels_list, dim_attr, features_rm_privacy = get_attr_list(FLAGS.dataset, labels, features_mat)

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

placeholders = get_placeholder(adj)
d_real, discriminator, ae_model = get_model(
    placeholders,
    num_features,
    num_nodes,
    features_nonzero,
    attr_labels_list[-1],
    dim_attr,
    name='global'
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
    name='global'
)

sess = tf.Session()
sess.run(tf.global_variables_initializer())
saver = tf.train.Saver(max_to_keep=1)
os.makedirs('data', exist_ok=True)
checkpoint_path = os.path.join('data', '{}_best_model.ckpt'.format(FLAGS.dataset))
best_val_score = None
best_epoch = 0
wait = 0

print(FLAGS.epochs)
print(FLAGS.dataset)

for epoch in range(FLAGS.epochs):
    print('Epoch: ' + str(epoch + 1) + ' started. \n')
    emb, emb_long, avg_cost, attr_loss, pri_loss, link_loss = update(
        ae_model,
        opt,
        sess,
        adj_norm,
        adj_label,
        features_tuple,
        placeholders,
        adj
    )
    print('Epoch: ' + str(epoch + 1) + ' updated. \n')

    if (epoch + 1) % FLAGS.eval_every == 0:
        emb_eval, emb_concat = update(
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
        scores = get_score(FLAGS.dataset, adj_orig, val_edges, val_edges_false, emb_eval)
        monitor_value = get_monitor_value(scores)
        print('Epoch: ' + str(epoch + 1) + '\n')
        print('Validation scores:\n')
        print_scores(scores)

        if best_val_score is None or monitor_value > best_val_score + FLAGS.early_stopping_min_delta:
            best_val_score = monitor_value
            best_epoch = epoch + 1
            wait = 0
            saver.save(sess, checkpoint_path)
            print('Best validation checkpoint updated.\n')
        else:
            wait += 1
            print('No validation improvement. Patience: {}/{}\n'.format(
                wait, FLAGS.early_stopping_patience
            ))
            if wait >= FLAGS.early_stopping_patience:
                print('Early stopping triggered at epoch {}.\n'.format(epoch + 1))
                break

print("Optimization Finished!")

if best_epoch > 0:
    saver.restore(sess, checkpoint_path)
    print('Restored best checkpoint from epoch {}.\n'.format(best_epoch))
else:
    print('No validation checkpoint was saved; using current model.\n')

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
scores = get_score(FLAGS.dataset, adj_orig, test_edges, test_edges_false, emb)
print('Final test scores:\n')
print_scores(scores)

folder = 'data/' + FLAGS.dataset + '_'
np.save(folder + 'emb.npy', emb)
f = open(folder + 'results.txt', 'a')
f.write(str(scores['utility_acc']) + '\n')
f.write(str(scores['utility_f1']) + '\n')
if 'utility_auc' in scores:
    f.write(str(scores['utility_auc']) + '\n')
    f.write(str(scores['utility_ap']) + '\n')
f.write(str(scores['privacy_lr_acc']) + '\n')
f.write(str(scores['privacy_lr_f1']) + '\n')
f.write(str(scores['privacy_mlp_acc']) + '\n')
f.write(str(scores['privacy_mlp_f1']) + '\n')
f.write(str(scores['privacy_svm_acc']) + '\n')
f.write(str(scores['privacy_svm_f1']) + '\n')
f.close()
