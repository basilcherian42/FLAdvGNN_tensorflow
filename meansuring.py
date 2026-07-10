from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import KFold, cross_val_score,cross_val_predict
from sklearn import  svm
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
import tensorflow.compat.v1 as tf
from sklearn.metrics import f1_score,accuracy_score
from dataset_metadata import (
    get_dataset_metadata,
    resolve_label_indices,
    resolve_privacy_indices,
    uses_link_prediction_utility,
)




def get_score(dataset,adj_orig,edges_pos, edges_neg, emb=None):
    #load attribute matrix 
    attr_label = np.load( 'data/{}_labels.npy'.format(dataset))

    metadata = get_dataset_metadata(dataset)
    utility_index, _ = resolve_label_indices(metadata, attr_label)
    privacy_indices = resolve_privacy_indices(metadata, attr_label)
    privacy_names = metadata.get(
        'privacy_label_names',
        ['privacy_{}'.format(index) for index in range(len(privacy_indices))]
    )
    zero_is_valid_label = metadata.get('zero_is_valid_label', False)

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    k_fold = KFold(5)
    results = {}

    if uses_link_prediction_utility(metadata):
        adj_rec = np.dot(emb, emb.T)
        preds = []
        preds_neg = []

        for e in edges_pos:
            preds.append(sigmoid(adj_rec[e[0], e[1]]))

        for e in edges_neg:
            preds_neg.append(sigmoid(adj_rec[e[0], e[1]]))

        preds_all = np.hstack([preds, preds_neg])
        labels_all = np.hstack([np.ones(len(preds)), np.zeros(len(preds_neg))])
        rounded_preds = np.rint(preds_all)

        results['utility_name'] = 'link_prediction'
        results['utility_acc'] = accuracy_score(labels_all, rounded_preds)
        results['utility_f1'] = f1_score(labels_all, rounded_preds, average='macro')
        results['utility_auc'] = roc_auc_score(labels_all, preds_all)
        results['utility_ap'] = average_precision_score(labels_all, preds_all)
    else:
        y = attr_label[:,utility_index]
        if zero_is_valid_label:
            X_emb_feat0 = emb
        else:
            filter_id = np.where(y==0)
            y = np.delete(y,filter_id,0)
            X_emb_feat0 = np.delete(emb,filter_id,0)
        clf = MLPClassifier(max_iter=500) #500
        predicted = cross_val_predict(clf, X_emb_feat0, y, cv=k_fold,n_jobs=-1)
        results['utility_name'] = 'attribute'
        results['utility_acc'] = accuracy_score(y,predicted)
        results['utility_f1'] = f1_score(y,predicted,average='macro')

    privacy_breakdown = []
    privacy_lr_accs = []
    privacy_lr_f1s = []
    privacy_mlp_accs = []
    privacy_mlp_f1s = []
    privacy_svm_accs = []
    privacy_svm_f1s = []

    for privacy_name, privacy_index in zip(privacy_names, privacy_indices):
        y = attr_label[:,privacy_index]
        if zero_is_valid_label:
            X_emb_feat2 = emb
        else:
            filter_id = np.where(y==0)
            y = np.delete(y,filter_id,0)
            X_emb_feat2 = np.delete(emb,filter_id,0)

        clf = LogisticRegression(max_iter=500, class_weight='balanced')
        predicted = cross_val_predict(clf, X_emb_feat2, y, cv=k_fold, n_jobs=-1)
        privacy_lr_acc = accuracy_score(y, predicted)
        privacy_lr_f1 = f1_score(y, predicted, average='macro')

        clf = svm.SVC(class_weight='balanced')
        predicted = cross_val_predict(clf, X_emb_feat2, y, cv=k_fold,n_jobs=-1)
        privacy_svm_acc = accuracy_score(y,predicted)
        privacy_svm_f1 = f1_score(y,predicted,average='macro')

        clf = MLPClassifier(max_iter=500) #500
        predicted = cross_val_predict(clf, X_emb_feat2, y, cv=k_fold,n_jobs=-1)
        privacy_mlp_acc = accuracy_score(y,predicted)
        privacy_mlp_f1 = f1_score(y,predicted,average='macro')

        privacy_lr_accs.append(privacy_lr_acc)
        privacy_lr_f1s.append(privacy_lr_f1)
        privacy_mlp_accs.append(privacy_mlp_acc)
        privacy_mlp_f1s.append(privacy_mlp_f1)
        privacy_svm_accs.append(privacy_svm_acc)
        privacy_svm_f1s.append(privacy_svm_f1)
        privacy_breakdown.append({
            'name': privacy_name,
            'lr_acc': privacy_lr_acc,
            'lr_f1': privacy_lr_f1,
            'mlp_acc': privacy_mlp_acc,
            'mlp_f1': privacy_mlp_f1,
            'svm_acc': privacy_svm_acc,
            'svm_f1': privacy_svm_f1,
        })

    results['privacy_lr_acc'] = float(np.mean(privacy_lr_accs))
    results['privacy_lr_f1'] = float(np.mean(privacy_lr_f1s))
    results['privacy_mlp_acc'] = float(np.mean(privacy_mlp_accs))
    results['privacy_mlp_f1'] = float(np.mean(privacy_mlp_f1s))
    results['privacy_svm_acc'] = float(np.mean(privacy_svm_accs))
    results['privacy_svm_f1'] = float(np.mean(privacy_svm_f1s))
    results['privacy_breakdown'] = privacy_breakdown

    return results
  
