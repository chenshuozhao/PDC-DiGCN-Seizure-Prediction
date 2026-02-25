# utils/metrics.py

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score


def compute_metrics(y_true, y_pred, y_prob=None):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except:
            auc = 0.0
    else:
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred)

    return accuracy, precision, recall, f1, auc, cm


def compute_accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def compute_precision(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)


def compute_recall(y_true, y_pred):
    return recall_score(y_true, y_pred, zero_division=0)


def compute_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, zero_division=0)


def compute_auc(y_true, y_prob):
    try:
        return roc_auc_score(y_true, y_prob)
    except:
        return 0.0


def compute_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)