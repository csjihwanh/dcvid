#!/bin/bash
# EPiC I2V camera-control inference over our 12 anchors (4 scenes x {static,turn_right,orbit}).
trap 'kill 0' SIGINT
cd /NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/EPiC
PY=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/epic/bin/python

export MODEL_PATH="./pretrained/CogVideoX-5b-I2V"
ckpt_path=./out/EPiC_pretrained/checkpoint-500.pt
video_root_dir="./data/test_i2v_ours"
out_dir="./out/EPiC_pretrained/test/ours_i2v"
n=$(ls ${video_root_dir}/videos/*.mp4 | wc -l)
echo "Running EPiC inference over ${n} clips -> ${out_dir}"

CUDA_VISIBLE_DEVICES=0 $PY inference/cli_demo_camera_i2v_pcd.py \
    --video_root_dir $video_root_dir \
    --base_model_path $MODEL_PATH \
    --controlnet_model_path $ckpt_path \
    --output_path "${out_dir}" \
    --start_camera_idx 0 \
    --end_camera_idx ${n} \
    --controlnet_weights 1.0 \
    --controlnet_guidance_start 0.0 \
    --controlnet_guidance_end 0.4 \
    --controlnet_input_channels 3 \
    --controlnet_transformer_num_attn_heads 4 \
    --controlnet_transformer_attention_head_dim 64 \
    --controlnet_transformer_out_proj_dim_factor 64 \
    --controlnet_transformer_out_proj_dim_zero_init \
    --vae_channels 16 \
    --num_frames 49 \
    --controlnet_transformer_num_layers 8 \
    --infer_with_mask \
    --pool_style 'max' \
    --seed 1
echo "EPiC INFERENCE DONE exit $?"
