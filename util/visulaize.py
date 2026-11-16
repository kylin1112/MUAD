import torch
import matplotlib.pyplot as plt
import numpy as np


def visulaize(tensor, output_path = None):
    tensor = tensor.float().cpu().detach().numpy()
    f, ax = plt.subplots(nrows=tensor.shape[0], ncols=tensor.shape[1], figsize=(50, 20))


    # tensor = torch.clip(tensor * 255, 0, 255).int()

    for i in range(tensor.shape[0]):
        for j in range(tensor.shape[1]):
            ax[i][j].axis("off")
            image = tensor[i][j].squeeze(0)
            image = np.rot90(image, k=1)
            ax[i][j].imshow(image, cmap='gray')

    # plt.savefig(output_path, bbox_inches='tight')
    plt.close(f)  # 关闭图像，避免内存泄漏

    # print(f"Visualization saved to {output_path}")
    # plt.show()

    return f
    
def visulaize_fmri(
    pred_logits: np.array,
    signal_vectors: np.array,
    mask: np.array,
    sample_idx: int,
    node_idxs: np.array,
    dataset_split: str,
    epoch: int,
):
    """
    Function to plot timeseries of model predictions as continuation of input data compared to
    ground truth. A grid of sub-lineplots will be logged to wandb, with len(sample_idxs) rows
    and len(node_idxs) columns
    Args:
        pred_logits:    numpy array of shape [batch_size, num_voxels, num_tokens, time_patch_preds]
        signal_vectors: numpy array of shape [batch_size, num_voxels, num_tokens, time_patch_preds]
        mask:           binary mask of shape [batch_size, num_voxels, num_tokens]
        sample_idx:     index of sample to plot; one per figure
        node_idxs:      indices of voxels to plot; affects how many columns in plot grid there will be
        dataset_split:  train, val, or test
        epoch:          training epoch
    Returns:
        fig:            the matplotlib figure object
    """
    fig, axes = plt.subplots(nrows=len(node_idxs), ncols=1, sharex=True, sharey=True)
    fig.set_figwidth(25)
    fig.set_figheight(3 * len(node_idxs))

    batch_size, num_voxels, num_tokens, time_patch_preds = pred_logits.shape

    # --- Plot Figure ---#
    for row_idx, node_idx in enumerate(node_idxs):
        ax = axes[row_idx]

        input_data_vals = []
        input_data_timepoints = []
        for token_idx in range(signal_vectors.shape[2]):
            input_data_vals += signal_vectors[sample_idx, node_idx, token_idx].tolist()
            start_timepoint = time_patch_preds * token_idx
            end_timepoint = start_timepoint + time_patch_preds
            input_data_timepoints += list(range(start_timepoint, end_timepoint))

            if mask[sample_idx, node_idx, token_idx] == 1:
                model_pred_vals = pred_logits[sample_idx, node_idx, token_idx].tolist()
                model_pred_timepoints = list(range(start_timepoint, end_timepoint))
                ax.plot(
                    model_pred_timepoints,
                    model_pred_vals,
                    marker=".",
                    markersize=3,
                    # label="Masked Predictions",
                    color="orange",
                )

        ax.plot(
            input_data_timepoints,
            input_data_vals,
            marker=".",
            markersize=3,
            # label="Input Data",
            color="green",
        )
        ax.set_title("Sample {}, Voxel {}".format(sample_idx, node_idx))
        ax.axhline(y=0.0, color="gray", linestyle="--", markersize=2)
        # ax.set_ylim(-3, 3)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.9))
    plt.tight_layout(rect=[0.03, 0.03, 0.95, 0.95])
    fig.supxlabel("Timepoint")
    fig.supylabel("Prediction Value")
    plt.suptitle(
        "Ground Truth Signal vs Masked Prediction\n({} Split, Epoch {})".format(
            dataset_split, epoch
        )
    )

    plt.close(fig)  # Close the figure to avoid displaying it immediately (if using interactive environments)
    return fig