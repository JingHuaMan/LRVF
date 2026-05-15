# LRVF

Official implementation of **Low-Rank Velocity Fields as a Structural Prior for Unsupervised 4D Medical Image Interpolation**. This work is **provisionally accepted by MICCAI 2026**.

LRVF performs endpoint-only unsupervised 4D medical image interpolation by predicting structured Tucker low-rank stationary velocity fields in a coarse-to-fine multi-scale framework.

![LRVF architecture](assets/architecture.png)

## Environment

This code is implemented with PyTorch. A typical environment should include:

- Python 3
- PyTorch with CUDA support
- nibabel
- numpy
- scipy
- scikit-image
- torchmetrics
- tqdm
- visdom, optional for training visualization

## Datasets

The paper evaluates on:

- ACDC: https://www.creatis.insa-lyon.fr/Challenge/acdc/
- 4D-Lung: https://www.cancerimagingarchive.net/collection/4d-lung/

Please follow the paper for image preprocessing details. In the experiments, ACDC volumes are resized to `160 x 160 x 16`, and 4D-Lung volumes are resized to `128 x 128 x 32`. Volumes are histogram-equalized and linearly normalized to `[0, 1]`.

The dataloader expects each split to be organized as:

```text
<DATA_ROOT>/
  0/
    video.nii.gz
    info.json
  1/
    video.nii.gz
    info.json
  2/
    video.nii.gz
    info.json
  ...
```

Each `video.nii.gz` should contain one 4D sequence. The code loads it as `T x 1 x D x H x W`.

Each `info.json` must provide the endpoint indices:

```json
{
  "n_first_frame": 0,
  "n_last_frame": 1
}
```

For ACDC, the endpoint frames correspond to end-diastolic and end-systolic phases. For 4D-Lung, the start/end frames correspond to the 0% and 50% respiratory phases.

## Training

Replace `<TRAIN_ROOT>`, `<GPU_ID>`, and `<RUN_ID>` with local values. If `--secondary_dirname` is omitted, the code creates a timestamped run directory.

```bash
python procedures/train.py --model_name LRVF --input_nc 1 --output_nc 1 --dataset_name video --batch_size 1 --optimizer adamw --optimizer_betas 0.9 0.99 --optimizer_eps 0.00000001 --optimizer_weight_decay 0.0001 --optimizer_lr 0.0002 --set_bias_norm_zero_weight_decay --lr_scheduler cosineannealinglr --epochs_num 500 --lr_scheduler_T_max 500 --lr_scheduler_eta_min 0.000005 --warmup_percentage 0.1 --save_epoch_freq 10 --name LRVF --secondary_dirname <RUN_ID> --display_port <PORT> --is_3d --grad_accum 8 --clip_norm 1 --data_dirname <TRAIN_ROOT> --ncc_win 3 7 7 --rank_coarse 64 --rank_mid 32 --rank_fine 8 --enc_num_blocks 2 --ms_loss_weights 0.2 0.3 0.5 --use_amp --cache_base_grid --lambda_mse 0.0 --lambda_ncc 1.0 --lambda_charb 1.0 --lambda_reg 0.05 --reg_loss h1 --preprocess --gpu_ids <GPU_ID>
```

## Validation

Validation scans checkpoints in `results/LRVF/<RUN_ID>/train/checkpoints`, evaluates them, and copies the best checkpoint as `best_*`.

```bash
python procedures/validation.py --phase val --model_name LRVF --input_nc 1 --output_nc 1 --dataset_name video --batch_size 1 --preprocess --metrics_list ncc --metrics_as_sort_index ncc --metrics_sort_mode max --ncc_window_size 9 --ncc_do_square --is_3d --name LRVF --secondary_dirname <RUN_ID> --data_dirname <VAL_ROOT> --rank_coarse 64 --rank_mid 32 --rank_fine 8 --enc_num_blocks 2 --cache_base_grid --use_amp --gpu_ids <GPU_ID>
```

## Testing

```bash
python procedures/test.py --model_name LRVF --input_nc 1 --output_nc 1 --dataset_name video --preprocess --batch_size 1 --metrics_list ncc mse mae nmse psnr nmi ssim --ncc_window_size 9 --is_3d --name LRVF --secondary_dirname <RUN_ID> --data_dirname <TEST_ROOT> --save_dataset_name <DATASET_NAME> --gpu_ids <GPU_ID> --load_epoch best --rank_coarse 64 --rank_mid 32 --rank_fine 8 --enc_num_blocks 2 --use_amp --cache_base_grid
```

## Citation

```bibtex
@inproceedings{li2026lrvf,
  title={Low-Rank Velocity Fields as a Structural Prior for Unsupervised 4D Medical Image Interpolation},
  author={Li, Haojin and Wang, Hengzhuo and Liu, Chang and Ma, Zhiheng and Li, Heng and Liu, Jiang},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  year={2026}
}
```
