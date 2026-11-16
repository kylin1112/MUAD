# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import math
from typing import Iterable

import util.lr_sched as lr_sched
import util.misc as misc
import torch
from iopath.common.file_io import g_pathmgr as pathmgr
from util.visulaize import visulaize, visulaize_fmri
from util.FC_cal import pearson_correlation_matrix

def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    log_writer=None,
    args=None,
    visualize=False,
    fp32=False,
):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.2f}"))
    # metric_logger.add_meter(
    #     "cpu_mem", misc.SmoothedValue(window_size=1, fmt="{value:.6f}")
    # )
    # metric_logger.add_meter(
    #     "cpu_mem_all", misc.SmoothedValue(window_size=1, fmt="{value:.6f}")
    # )
    # metric_logger.add_meter(
    #     "gpu_mem", misc.SmoothedValue(window_size=1, fmt="{value:.2f}")
    # )
    # metric_logger.add_meter(
    #     "mask_ratio", misc.SmoothedValue(window_size=1, fmt="{value:.2f}")
    # )
    header = "Epoch: [{}]".format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print("log_dir: {}".format(log_writer.log_dir))

    for data_iter_step, (fmri_samples, T1_samples) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )

        fmri_samples = fmri_samples.to(device, non_blocking=True)
        T1_samples = T1_samples.to(device, non_blocking=True)
        attn = pearson_correlation_matrix(fmri_samples)
        attn = attn.to(device)
        if len(T1_samples.shape) == 6:
            b, r, t, c, h, w = T1_samples.shape
            T1_samples = T1_samples.reshape(b * r, t, c, h, w)

        with torch.cuda.amp.autocast(enabled=not fp32):
            loss, loss_T1, loss_fmri, loss_c, _, _, vis, pred_fmri, mask_fmri = model(
                fmri_samples,
                T1_samples,
                mask_ratio=args.mask_ratio,
                visualize=visualize,
                contrastive_weight = args.contrastive_weight,
                attn = attn,
            )

        loss_value = loss.item()
        loss_T1_value = loss_T1.item()
        loss_fmri_value = loss_fmri.item()
        loss_c_value = loss_c.item()

        if not math.isfinite(loss_value):
            raise Exception("Loss is {}, stopping training".format(loss_value))

        loss /= accum_iter
        loss_scaler(
            loss,
            optimizer,
            parameters=model.parameters(),
            update_grad=(data_iter_step + 1) % accum_iter == 0,
            clip_grad=args.clip_grad,
        )

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        metric_logger.update(loss_T1=loss_T1_value)
        metric_logger.update(loss_fmri=loss_fmri_value)
        metric_logger.update(loss_c=loss_c_value)
        # metric_logger.update(cpu_mem=misc.cpu_mem_usage()[0])
        # metric_logger.update(cpu_mem_all=misc.cpu_mem_usage()[1])
        # metric_logger.update(gpu_mem=misc.gpu_mem_usage())
        # metric_logger.update(mask_ratio=args.mask_ratio)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        loss_T1_value_reduce = misc.all_reduce_mean(loss_T1_value)
        loss_fmri_value_reduce = misc.all_reduce_mean(loss_fmri_value)
        loss_c_value_reduce = misc.all_reduce_mean(loss_c_value)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int(
                (data_iter_step / len(data_loader) + epoch) * 1000 * args.repeat_aug
            )
            log_writer.add_scalar("train_loss", loss_value_reduce, epoch_1000x)
            log_writer.add_scalar("lr", lr, epoch_1000x)
            log_writer.add_scalar("train_loss_T1", loss_T1_value_reduce, epoch_1000x)
            log_writer.add_scalar("train_loss_fmri", loss_fmri_value_reduce, epoch_1000x)
            log_writer.add_scalar("train_loss_c", loss_c_value_reduce, epoch_1000x)


            # Log images at a specified step interval
            if visualize and epoch_1000x % 500 == 0:  # Example step interval for logging images
                ### T1 visualize
                image_T1 = visulaize(
                    vis[0].permute(0, 2, 1, 3, 4),
                    )
                log_writer.add_figure('train_image_T1', image_T1, epoch_1000x)

                ### fMRI visualize
                batch, num_voxels, num_patch_tokens, num_time_points_seg = pred_fmri.shape
                fmri_samples = torch.reshape(fmri_samples, [batch, num_voxels, num_patch_tokens, num_time_points_seg]).float()

                # --> [batch_size, num_voxels, unmasked_timepoints_per_voxel, hidden_size]
                image_fmri = visulaize_fmri(
                    pred_logits=pred_fmri,
                    signal_vectors=fmri_samples,
                    mask=mask_fmri,
                    sample_idx=0,
                    node_idxs=[0, 100, 200],
                    dataset_split="train",
                    epoch=epoch,
                )
                log_writer.add_figure('train_image_fmri', image_fmri, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(data_loader, model, device, epoch: int, log_writer=None, args=None, visualize=False,):

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = "Test:"

    accum_iter = args.accum_iter
    # switch to evaluation mode
    model.eval()

    for data_iter_step, (fmri_samples, T1_samples) in enumerate(metric_logger.log_every(data_loader, 10, header)):

        fmri_samples = fmri_samples.to(device, non_blocking=True)
        T1_samples = T1_samples.to(device, non_blocking=True)
        attn = pearson_correlation_matrix(fmri_samples)
        attn = attn.to(device)
        if len(T1_samples.shape) == 6:
            b, r, t, c, h, w = T1_samples.shape
            T1_samples = T1_samples.reshape(b * r, t, c, h, w)

        with torch.cuda.amp.autocast(enabled=not args.fp32):
            loss, loss_T1, loss_fmri, loss_c, _, _, vis, pred_fmri, mask_fmri = model(
                fmri_samples,
                T1_samples,
                mask_ratio=args.mask_ratio,
                visualize=visualize,
                contrastive_weight = args.contrastive_weight,
                attn = attn,
            )

        loss_value = loss.item()
        loss_T1_value = loss_T1.item()
        loss_fmri_value = loss_fmri.item()
        loss_c_value = loss_c.item()

        batch_size = T1_samples.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.update(loss_T1=loss_T1.item())
        metric_logger.update(loss_fmri=loss_fmri.item())
        metric_logger.update(loss_c=loss_c.item())
        
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('val_loss', loss_value, epoch_1000x)
            log_writer.add_scalar("val_loss_T1", loss_T1_value, epoch_1000x)
            log_writer.add_scalar("val_loss_fmri", loss_fmri_value, epoch_1000x)
            log_writer.add_scalar("val_loss_c", loss_c_value, epoch_1000x)

            # Log images at a specified step interval
            if visualize and epoch_1000x % 500 == 0:  # Example step interval for logging images
                image = visulaize(
                    vis[0].permute(0, 2, 1, 3, 4),
                    )
                log_writer.add_figure('val_image_T1', image, epoch_1000x)
        
                ### fMRI visualize
                batch, num_voxels, num_patch_tokens, num_time_points_seg = pred_fmri.shape
                fmri_samples = torch.reshape(fmri_samples, [batch, num_voxels, num_patch_tokens, num_time_points_seg]).float()

                # --> [batch_size, num_voxels, unmasked_timepoints_per_voxel, hidden_size]
                image_fmri = visulaize_fmri(
                    pred_logits=pred_fmri,
                    signal_vectors=fmri_samples,
                    mask=mask_fmri,
                    sample_idx=0,
                    node_idxs=[0, 100, 200],
                    dataset_split="val",
                    epoch=epoch,
                )
                log_writer.add_figure('val_image_fmri', image_fmri, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* val_loss {losses.global_avg:.3f}'
        .format(losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
