import torch
import numpy as np

def pearson_correlation_matrix(batch_data):
    # batch_data is of shape [8, 424, 200]
    batch_size = batch_data.shape[0]
    n_samples = batch_data.shape[1]
    n_features = batch_data.shape[2]

    # Initialize the result tensor to hold the correlation matrices for each sample
    correlation_matrices = torch.zeros((batch_size, n_samples, n_samples))

    # Iterate through the batch
    for i in range(batch_size):
        sample_data = batch_data[i].cpu().numpy()  # Convert to NumPy array for using scipy
        # Compute the Pearson correlation matrix for each individual
        corr_matrix = np.corrcoef(sample_data)  # Pearson correlation on transposed data
        correlation_matrices[i] = torch.tensor(corr_matrix)  # Convert the result back to a tensor

    return correlation_matrices
