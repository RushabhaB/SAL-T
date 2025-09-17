import torch 

eps = 1e-9

def AngleMSE(outputs,targets,src_number):
    sorted_outputs = torch.sort(outputs[:,:src_number[0]],dim=-1)[0]
    sorted_targets = targets[:,:src_number[0]]
    return torch.mean((sorted_outputs-sorted_targets)**2)

def AngleMseNan(outputs, targets, src_number):
    """
    Calculates the Mean Squared Error (MSE) between outputs and targets,
    ignoring any NaN values in the outputs.

    If the number of non-NaN values is less than or equal to 500, it returns NaN
    to indicate that the result is not statistically significant.

    Args:
        outputs (torch.Tensor): The model's predictions, which may contain NaNs.
        targets (torch.Tensor): The ground truth values.
        src_number (torch.Tensor): A tensor indicating the number of valid sources
                                   for slicing the outputs and targets.

    Returns:
        torch.Tensor: A single tensor containing the calculated MSE or NaN.
    """
  
    sorted_outputs = torch.sort(outputs[:, :src_number[0]], dim=-1)[0]
    sorted_targets = targets[:, :src_number[0]]

    # --- NaN Handling Logic ---

    # 1. Create a boolean mask to identify non-NaN values in the outputs
    #    The '~' inverts the mask, so 'True' indicates a valid number.
    nan_mask_batch = torch.all(~torch.isnan(sorted_outputs),dim=-1)

    # 2. Count the number of valid (non-NaN) data points
    num_non_nan = torch.sum(nan_mask_batch)

    # 3. Perform the statistical significance check
    if num_non_nan <= 500:
        # If there are 500 or fewer valid points, return a single NaN value
        return torch.tensor(float('nan'))

    valid_outputs = sorted_outputs[nan_mask_batch]
    valid_targets = sorted_targets[nan_mask_batch]

    # 5. Compute the MSE on the clean, valid data
    mse = torch.mean((valid_outputs - valid_targets)**2)
    
    return mse

def AngleAE(outputs,targets,src_number):
    sorted_outputs = torch.sort(outputs[:,:src_number[0]],dim=-1)[0]
    sorted_targets = targets[:,:src_number[0]]
    return torch.mean(torch.abs(sorted_outputs-sorted_targets))

def InverseHuberLoss(outputs,targets,src_number):
    sorted_outputs = torch.sort(outputs[:,:src_number[0]],dim=-1)[0]
    sorted_targets = targets[:,:src_number[0]]
    diff = sorted_outputs - sorted_targets
    loss = 0.5 * (torch.abs(diff) * torch.sqrt(diff ** 2 + 1) + torch.log(torch.abs(diff) + torch.sqrt(diff**2 +1) + eps))
    return torch.mean(loss)


loss_dict = {
    'AngleMSE': AngleMSE,
    'AngleAE': AngleAE,
    'InverseHuberLoss': InverseHuberLoss
}