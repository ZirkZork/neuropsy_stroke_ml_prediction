#!/bin/bash
# v3.2

# arg 1 -> training setup
# arg 2 -> split list file

logs_dir=logs
# create the logs dir if it doesn't exist
[ ! -d "$logs_dir" ] && mkdir -p "$logs_dir"

data_dir=/home/gmenon/data/

# print the .submit header
printf "# The environment
universe       = vanilla
getenv         = True
request_cpus   = 4
request_memory = 24G

# Execution
initial_dir    = /home/gmenon/cluster_python_scripts
executable     = python_script_wrapper.sh
\n"

# loop through each run

while IFS="," read -r split_id split_file remaining_col; do
    printf "arguments = cluster_svm_permutation_training.py %s %s\n" "${data_dir}$1" " $(dirname $(realpath $2))/${split_file}"
    printf "log       = ../%s/\$(Cluster)_\$(Process)_svm_permutations_%s.log\n" "${logs_dir}" "${split_id}"
    printf "output    = ../%s/\$(Cluster)_\$(Process)_svm_permutations_%s.out\n" "${logs_dir}" "${split_id}"
    printf "error     = ../%s/\$(Cluster)_\$(Process)_svm_permutations_%s.err\n" "${logs_dir}" "${split_id}"
    printf "Queue\n\n"
done < <(tail -n +2 $2)
