#!/bin/bash
NUM_PROCESSES=22
export PYTHONPATH=./minimal_bp_decoder/src_python:$PYTHONPATH
mkdir -p data
echo ""
echo "Flip-only ranking on [[144,12,12]] (2000 shots)"
python compare.py \
    --d 12 \
    --num_processes $NUM_PROCESSES \
    --l 12 \
    --m 6 \
    --p_list "[0.001, 0.002, 0.003, 0.005, 0.01]" \
    --w_min 1 \
    --w_max 10 \
    --topk_list "[10, 20, 50]" \
    --n_sample_list "[1, 3, 10]" \
    --methods "random" \
    --shots 2000 \
    --seed 12345 \
    --max_iter 100 \
    --a_x "[3]" \
    --a_ys "[1, 2]" \
    --b_xs "[1, 2]" \
    --b_y "[3]" \
    --out data/compare_random_2000.csv