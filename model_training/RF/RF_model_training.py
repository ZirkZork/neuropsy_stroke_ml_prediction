
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import time
import pickle as pkl
import copy
import numpy as np
import functools as funky

import sklearn.ensemble as ensemble_models
import sklearn.svm as svm
from sklearn import metrics
from sklearn.metrics import RocCurveDisplay
from sklearn import inspection
import sklearn.model_selection as sklms
import imblearn.pipeline as pl
import imblearn.under_sampling as imbus
import imblearn.ensemble as imb_ensemble_models
import matplotlib.pyplot as plt

from tkinter.filedialog import askopenfilename

## settings
verbose = 1

setup_file_name = askopenfilename()
with open(setup_file_name, "rb") as f:
    training_setup = pkl.load(f)

predictive_features = training_setup["features"]
prediction_targets = training_setup["targets"]

prediction_positive_category = training_setup["prediction_positive_category"]
prediction_negative_category = [var for var in np.unique(prediction_targets) if var != prediction_positive_category].pop()

random_state = 0

X_train, X_test, y_train, y_test = sklms.train_test_split(predictive_features, prediction_targets, test_size=0.3, stratify=prediction_targets, random_state=random_state)

#predictive_features = X_train
#prediction_targets = y_train

#split_generator = sklms.LeaveOneOut()
split_generator = sklms.StratifiedKFold(10)

test_labels = {}
predicted_labels = {}

n_estimators=50

models = {
    "undersample": imb_ensemble_models.BalancedRandomForestClassifier(n_estimators=n_estimators, random_state=random_state, max_features="sqrt"),
    "balanced_bootstrap": ensemble_models.RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, max_features="sqrt", oob_score=True, class_weight="balanced_subsample"),
    "basic_rf": ensemble_models.RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, max_features="sqrt"),
}

for name in models.keys():
    test_labels[name] = []
    predicted_labels[name] = []


for i, (training_samples_indices, test_samples_indices) in enumerate(split_generator.split(predictive_features, prediction_targets)):

    if i % 10 == 9:
        print(f"Split {i+1} of {len(prediction_targets)}")
    
    ## setup for training in the split
    split_start_time = time.time()

    # training set for the split
    inner_training_features = predictive_features[training_samples_indices]
    inner_training_targets = prediction_targets[training_samples_indices]

    
    for name, model in models.items():
        model.fit(inner_training_features, inner_training_targets)
        
        inner_test_features = predictive_features[test_samples_indices]
        inner_test_labels = prediction_targets[test_samples_indices]

        inner_model_prediction = model.predict_proba(inner_test_features)

        test_labels[name].extend(inner_test_labels)
        predicted_labels[name].extend(inner_model_prediction)

ax = plt.subplot()

for name in models.keys():
    pos_true_labels = np.asarray(test_labels[name]) == models[name].classes_[0]
    pos_prediction_probabilities = np.asarray(predicted_labels[name]).T[0]

    fpr, tpr, thresholds = metrics.roc_curve(pos_true_labels, pos_prediction_probabilities)

    j_scores = tpr - fpr

    threshold = thresholds[np.argmax(j_scores)]
    #threshold = thresholds[np.argmin(abs(tpr - (1-fpr)))]
    #threshold = thresholds[np.argmax([metrics.f1_score(pos_true_labels, pos_prediction_probabilities>= t, average="weighted") for t in thresholds])]
    #threshold = thresholds[np.argmax([metrics.accuracy_score(pos_true_labels, pos_prediction_probabilities>= t) for t in thresholds])]
    #threshold = 0.5

    print(f"{name} - threshold: {threshold}")

    #print(f"{name} - roc auc: {metrics.roc_auc_score(pos_true_labels, pos_prediction_probabilities)}")

    print(f"{name} - accuracy: {metrics.accuracy_score(pos_true_labels, pos_prediction_probabilities >= threshold):.4f}")

    #print(f"{name} - f1: {metrics.f1_score(pos_true_labels, pos_prediction_probabilities>= threshold, average="weighted"):.4f}")

    print(f"{name} - sensitivity: {metrics.recall_score(pos_true_labels, pos_prediction_probabilities>= threshold):.4f}")

    print(f"{name} - specificity: {metrics.recall_score(~pos_true_labels, pos_prediction_probabilities< threshold):.4f}")


    RocCurveDisplay.from_predictions(pos_true_labels, pos_prediction_probabilities, name=name, ax=ax)

    #metrics.PrecisionRecallDisplay.from_predictions(pos_true_labels, pos_prediction_probabilities, name=name, ax=ax)

    #inspection.permutation_importance(predictive_features, prediction_targets, "f1_weighted")

plt.legend()
plt.show()


for name, model in models.items():
    model.fit(predictive_features, prediction_targets)
    
    holdout_model_prediction = model.predict_proba(X_test)[:, 0]
    
    holdout_model_prediction_labeled = holdout_model_prediction >= threshold

    print(f"{name} - accuracy: {metrics.accuracy_score(y_test == prediction_positive_category, holdout_model_prediction_labeled):.4f}")

    #print(f"{name} - f1: {metrics.f1_score(y_test == prediction_positive_category, holdout_model_prediction_labeled, average="weighted"):.4f}")

    #print(f"{name} - sensitivity: {metrics.recall_score(y_test == prediction_positive_category, holdout_model_prediction_labeled):.4f}")

    #print(f"{name} - specificity: {metrics.recall_score(y_test != prediction_positive_category, ~holdout_model_prediction_labeled):.4f}")


