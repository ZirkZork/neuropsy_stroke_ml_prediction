 
#!/usr/bin/env python
# -*- coding: utf-8 -*-

from scipy import stats as scats
import numpy as np
import pandas as pd
import pickle as pkl
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utility_functions import UI_windows as uiiai

from tkinter.filedialog import askopenfilename
import sklearn.model_selection as sklms

filepath_dict = {
    "data_file": "file",
    "setup_file": "file",
}
filepath_dict = uiiai.data_choose_file_paths(filepath_dict)

data_filepath = filepath_dict["data_file"]
setup_filepath = filepath_dict["setup_file"]

with open(setup_filepath, "rb") as f:
    setup_dict= pkl.load(f)
data_file = pd.read_excel(data_filepath)

subject_id_variable = "sub_id"

score_variable = "aclk_score"
lesion_size_variable = "lesion_size"

included_data = np.asarray([sub in setup_dict["subject_ids"] for sub in data_file[subject_id_variable]])

scores = np.asarray(data_file[included_data][score_variable])
lesion_sizes = np.asarray(data_file[included_data][lesion_size_variable])

regression = scats.linregress(lesion_sizes, scores)

collected_predictions = []
collected_truths = []

split_generator = sklms.RepeatedKFold(n_splits=10, n_repeats=10)
for i, (training_samples_indices, test_samples_indices) in enumerate(split_generator.split(scores, lesion_sizes)):
    training_lesion_sizes = lesion_sizes[training_samples_indices]
    training_scores = scores[training_samples_indices]

    testing_lesion_sizes = lesion_sizes[test_samples_indices]
    testing_scores = scores[test_samples_indices]

    regression = scats.linregress(training_lesion_sizes, training_scores)

    intercept = regression.intercept
    slope = regression.slope

    predictions = intercept + slope * testing_lesion_sizes

    collected_predictions.extend(predictions)
    collected_truths.extend(testing_scores)
    
predicted_aphasic = np.asarray(collected_predictions)<33
true_aphasic = np.asarray(collected_truths)<33

true_prediction = predicted_aphasic == true_aphasic
