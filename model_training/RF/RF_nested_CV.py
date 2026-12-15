
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import time
import pickle as pkl
import numpy as np

import sklearn.ensemble as ensemble_models
import sklearn.model_selection as sklms
from sklearn.inspection import permutation_importance
from sklearn import metrics
from sklearn.metrics import RocCurveDisplay

from matplotlib import pyplot as plt

from tkinter.filedialog import askopenfilename

setup_file_name = askopenfilename()
with open(setup_file_name, "rb") as f:
    training_setup = pkl.load(f)

predictive_features = training_setup["features"]
prediction_targets = training_setup["targets"]

prediction_positive_category = training_setup["prediction_positive_category"]
prediction_negative_category = [var for var in np.unique(prediction_targets) if var != prediction_positive_category].pop()

random_state = 0

inner_model_predictions = []
inner_test_labels = []
best_params=[]
best_scores=[]
metric_scores = []

#split_generator = sklms.StratifiedKFold(10, shuffle=True, random_state=random_state)
split_generator = sklms.RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=random_state)

param_grid = {
    "n_estimators": [100, 200],
    "max_features": ['sqrt', 'log2'],
    "min_samples_split": [2, 5, 10],
    "max_depth": [10, 20, 30, None],
    "class_weight": ['balanced_subsample', None]
}

model = ensemble_models.RandomForestClassifier(random_state=random_state, n_jobs=-1)
cross_validator = sklms.GridSearchCV(model, param_grid=param_grid, scoring="roc_auc", n_jobs=-1, refit=True)

#ax = plt.subplot()

for i, (training_samples_indices, test_samples_indices) in enumerate(split_generator.split(predictive_features, prediction_targets)):

    
    ## setup for training in the split
    split_start_time = time.time()

    # training set for the split
    inner_training_features = predictive_features[training_samples_indices]
    inner_training_targets = prediction_targets[training_samples_indices]

    
    cross_validator.fit(inner_training_features, inner_training_targets)
    classes = cross_validator.classes_
    inner_test_features = predictive_features[test_samples_indices]

    inner_model_prediction = cross_validator.predict_proba(inner_test_features)
    inner_test_label = prediction_targets[test_samples_indices]

    #RocCurveDisplay.from_predictions(inner_test_label == classes[0], inner_model_prediction[:,0], ax=ax)
    fpr, tpr, thresholds = metrics.roc_curve(inner_test_label == classes[0], inner_model_prediction[:,0])
    j_scores = tpr - fpr

    best_threshold = thresholds[np.argmax(j_scores)]

    f1 = metrics.f1_score(inner_test_label == classes[0], inner_model_prediction[:,0] >= best_threshold)
    accuracy = metrics.accuracy_score(inner_test_label == classes[0], inner_model_prediction[:,0] >= best_threshold)
    sensitivity = metrics.recall_score(inner_test_label == classes[0], inner_model_prediction[:,0] >= best_threshold)
    specificity = metrics.recall_score(inner_test_label == classes[1], inner_model_prediction[:,0] < best_threshold)
    roc_auc = metrics.roc_auc_score(inner_test_label == classes[0], inner_model_prediction[:,0])

    metric_dict = {
        "f1": f1,
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_threshold": best_threshold,
        "roc_auc": roc_auc,
    }

    metric_scores.append(metric_dict)
    
    inner_model_predictions.extend(inner_model_prediction)
    inner_test_labels.extend(inner_test_label)

    best_params.append(cross_validator.best_params_)

    print(f"Split {i+1} of {split_generator.get_n_splits()} took {time.time()-split_start_time:.1f}s")
#plt.show()

inner_model_predictions = np.asarray(inner_model_predictions)
inner_test_labels = np.asarray(inner_test_labels)

fpr, tpr, thresholds = metrics.roc_curve(inner_test_labels == classes[0], inner_model_predictions[:,0])
j_scores = tpr - fpr

best_threshold = thresholds[np.argmax(j_scores)]

f1 = metrics.f1_score(inner_test_labels == classes[0], inner_model_predictions[:,0] >= best_threshold)
accuracy = metrics.accuracy_score(inner_test_labels == classes[0], inner_model_predictions[:,0] >= best_threshold)
sensitivity = metrics.recall_score(inner_test_labels == classes[0], inner_model_predictions[:,0] >= best_threshold)
specificity = metrics.recall_score(inner_test_labels == classes[1], inner_model_predictions[:,0] < best_threshold)
roc_auc = metrics.roc_auc_score(inner_test_labels == classes[0], inner_model_predictions[:,0])

print(f"f1: {f1:.3f}\naccuracy: {accuracy:.3f}\nsensitivity: {sensitivity:.3f}\nspecificity: {specificity:.3f}\nroc_auc: {roc_auc:.3f}\n")

RocCurveDisplay.from_predictions(inner_test_labels == classes[0], inner_model_predictions[:,0])

cross_validator.fit(predictive_features, prediction_targets)
best_model = cross_validator.best_estimator_

impurity_importances = best_model.feature_importances_
#permutation_importances = permutation_importance(best_model, predictive_features, prediction_targets, scoring="accuracy", n_repeats=10)
