import numpy as np
from scipy.special import erfc
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import numpy as np
from scipy.special import erfc
import math
from typing import List
import os
from scipy.io import loadmat
import sys
from contextlib import contextmanager
import psutil
import h5py
import torch.nn as nn


def dataset_exceeds_memory(file_path, dataset_name,N_datapoints=None):
    """
    Checks if an HDF5 dataset's size exceeds available system memory.

    Args:
        file_path (str): The path to the HDF5 file.
        dataset_name (str): The name of the dataset within the file.

    Returns:
        bool: True if dataset size > available memory, False otherwise.
    """
    try:
        # Get the dataset's size in bytes
        with h5py.File(file_path, 'r') as f:
            dset = f[dataset_name]
            if N_datapoints is not None:
                dataset_bytes = (dset.size/dset.shape[0])*N_datapoints * dset.dtype.itemsize
            else:
                dataset_bytes = dset.size * dset.dtype.itemsize

        # Get available system memory in bytes
        available_memory_bytes = psutil.virtual_memory().available

        # Print the comparison for clarity
        print(f"--- Checking '{dataset_name}' ---")
        print(f"Dataset Size:      {dataset_bytes / (1024**3):.2f} GB")
        print(f"Available Memory:  {available_memory_bytes / (1024**3):.2f} GB")

        # Compare and return the result
        return dataset_bytes > available_memory_bytes

    except FileNotFoundError:
        print(f"Error: File not found at '{file_path}'")
        return False
    except KeyError:
        print(f"Error: Dataset '{dataset_name}' not found in the file.")
        return False

def sanitize_for_json(data):
    """
    Recursively converts NumPy data types in a dictionary or list
    to JSON-serializable Python types.
    """
    if isinstance(data, dict):
        return {key: sanitize_for_json(value) for key, value in data.items()}
    elif isinstance(data, (list, tuple)):
        return [sanitize_for_json(item) for item in data]
    elif isinstance(data, (np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
        return int(data)
    elif isinstance(data, ( np.float16, np.float32, np.float64)):
        return float(data)
    elif isinstance(data, np.ndarray):
        return data.tolist()
    else:
        return data



@contextmanager
def suppress_stdout():
    """A context manager to temporarily suppress both stdout and stderr."""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

def dir_path(path):
    if not os.path.isdir(path):
        os.mkdir(path)
    return path

def file_path(path):
    if os.path.isfile(path) or path == None:
        return path
    else:
        raise ValueError('{} is not a valid file'.format(path))


def check_device(device):
    if device == 'cpu':
        return device
    elif torch.cuda.is_available():
        count = torch.cuda.device_count()
        for i in range(count):
            if device == 'cuda:'+str(i):
                return device
        raise ValueError('{} not found in the available cuda or cpu list'.format(device))
    else:
        raise ValueError('{} is not a valid cuda or cpu device'.format(device))

def get_device_name(device: torch.device):
    device = device_to_string(device)
    if device[:4] == 'cuda':
        return torch.cuda.get_device_name(int(device[-1])) # print the GPU
    else:
        return device

def device_to_string(device: torch.device) -> str:
    """
    Converts a torch.device object to its string representation.
    
    Example:
        torch.device('cuda', 0) -> 'cuda:0'
        torch.device('cpu') -> 'cpu'
    """
    if device.type == 'cpu':
        return 'cpu'
    
    # For CUDA devices, the index will not be None
    if device.index is not None:
        return f"{device.type}:{device.index}"
    
    # Fallback for cases like torch.device('cuda') where index is implicit
    return f"{device.type}:{torch.cuda.current_device()}"

class NPR:
    """
    Adapted from Wessels code on MathFileWorks
    @author: Rushabha Balaji

    A PyTorch class for Near-Perfect Reconstruction (NPR) filter banks.

    This class encapsulates the entire workflow for creating, analyzing, and
    synthesizing signals using an NPR filter bank. The filter coefficients are
    generated once upon instantiation based on the provided parameters, making
    subsequent analysis and synthesis operations highly efficient.

    The implementation is a refactoring and optimization of the original
    `npr_coeff`, `npr_analysis_torch`, and `npr_synthesis_torch` functions.

    Args:
        N (int): The total number of channels in the filter bank (must be even).
        L (int): The number of filter taps per channel.
        K (float, optional): A shape parameter for the root-raised error function
                             used in filter design. If None, a default value optimized
                             for the given `L` is used. Defaults to None.
        device (str or torch.device, optional): The device to run the computations on
                                                ('cpu' or 'cuda'). Defaults to 'cpu'.
    """

    def __init__(self, N: int, L: int, K: float = None, device: str = 'cpu'):
        if N % 2 != 0:
            raise ValueError("N (number of channels) must be an even number.")

        self.N = N
        self.L = L
        self.K = K
        self.M = N // 2  # Number of prototype filters
        self.device = torch.device(device)

        # Generate coefficients and move to the specified device
        coeff_np = self._generate_coeffs()
        coeff_np = (coeff_np / np.linalg.norm(coeff_np,ord=2)) 
        self.coeff = torch.tensor(coeff_np, dtype=torch.float32, device=self.device)
        self.l_coeff = self.coeff.shape[1]

        # Pre-compute convolution weights for analysis and synthesis
        self.conv_padding = self.l_coeff - 1
        self.analysis_weights = self.coeff.unsqueeze(1)
        self.synthesis_weights = torch.flip(self.coeff, dims=[1]).unsqueeze(1)

    @staticmethod
    def _rrerf(F: np.ndarray, K: float, M: int) -> np.ndarray:
        """
        Calculates the root-raised error function.
        Helper for _generate_coeffs.
        """
        x = K * (2 * M * F - 0.5)
        return np.sqrt(0.5 * erfc(x))

    def _generate_coeffs(self) -> np.ndarray:
        """
        Generates the NPR filter bank coefficients.
        This is a Python translation of the MATLAB script NPR_COEFF.
        """
        # Use default K if not provided. These values minimize reconstruction error.
        if self.K is None:
            k_defaults = {
                8: 4.853, 10: 4.775, 12: 5.257, 14: 5.736, 16: 5.856,
                18: 7.037, 20: 6.499, 22: 6.483, 24: 7.410, 26: 7.022,
                28: 7.097, 30: 7.755, 32: 7.452, 48: 8.522, 64: 9.457,
                96: 10.785, 128: 11.5, 192: 11.5, 256: 11.5
            }
            self.K = k_defaults.get(self.L, 8.0)

        total_points = self.L * self.M
        F = np.arange(total_points) / total_points
        A = self._rrerf(F, self.K, self.M)

        # Enforce Hermitian symmetry for a real-valued impulse response
        k = np.arange(1, total_points // 2)
        A[total_points - k] = np.conj(A[k])
        A[total_points // 2] = 0

        # Compute impulse response via IFFT
        B = np.real(np.fft.ifft(A))
        B = np.fft.fftshift(B)

        # Normalize and reshape to get final coefficients
        B_normalized = B / np.sum(B)
        # Use order='F' to match MATLAB's column-major reshaping
        coeff = B_normalized.reshape((self.M, self.L), order='F')
        return coeff

    def analyze(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs NPR analysis filter bank on a batch of signals.

        Args:
            x (torch.Tensor): A 3D input signal tensor with shape
                              [batch, array_size, time_samples].

        Returns:
            torch.Tensor: A 4D tensor of complex-valued channel outputs, with shape
                          [batch, array_size, 2*N, M_blocks], where M_blocks is the
                          number of time blocks in the sub-sampled domain.
        """
        # Ensure input tensor is on the correct device
        if x.device != self.device:
            x = x.to(self.device)

        batch_size, array_size, time_samples = x.shape

        # --- 1. Padding ---
        M_blocks = math.ceil(time_samples / self.M)
        L_padded = M_blocks * self.M
        padding_amount = L_padded - time_samples
        x_padded = F.pad(x, (0, padding_amount))

        # --- 2. Polyphase Decomposition ---
        # Branch 1 (real part)
        x1 = x_padded.reshape(batch_size, array_size, M_blocks, self.M).transpose(-2, -1)

        # Branch 2 (complex part after frequency shift)
        phi = torch.arange(L_padded, device=self.device, dtype=torch.float32)
        phi = (phi % self.N) * (torch.pi / self.M)
        exp_phi = torch.exp(1j * phi)
        x_shifted = x_padded * exp_phi
        x2 = x_shifted.reshape(batch_size, array_size, M_blocks, self.M).transpose(-2, -1)

        # --- 3. Filtering ---
        # Reshape for grouped convolution: [B*A, N, M]
        x1_conv_in = x1.reshape(batch_size * array_size, self.M, M_blocks)
        x2_conv_in = x2.reshape(batch_size * array_size, self.M, M_blocks)

        # Apply causal padding
        x1_padded_conv = F.pad(x1_conv_in, (self.conv_padding, 0))
        x2_padded_conv = F.pad(x2_conv_in, (self.conv_padding, 0))

        # Apply filters via grouped convolution
        y1_filtered_flat = F.conv1d(x1_padded_conv, self.analysis_weights.to(x1_padded_conv.dtype), groups=self.M)
        y2_filtered_flat = F.conv1d(x2_padded_conv, self.analysis_weights.to(x2_padded_conv.dtype), groups=self.M)

        # Reshape back to [batch, array_size, M, M_blocks]
        y1_filtered = y1_filtered_flat.reshape(batch_size, array_size, self.M, M_blocks)
        y2_filtered = y2_filtered_flat.reshape(batch_size, array_size, self.M, M_blocks)

        # --- 4. Synthesis IFFT ---
        y1 = torch.fft.ifft(y1_filtered, n=self.M, dim=-2) * self.M
        y2 = torch.fft.ifft(y2_filtered, n=self.M, dim=-2) * self.M

        # --- 5. Assemble Output ---
        y_stacked = torch.stack((y1, y2), dim=2)
        # Reshape to [B, A, N, M_blocks]
        return y_stacked.permute(0, 1, 3, 2, 4).reshape(batch_size, array_size, self.N, M_blocks)


    def synthesize(self, y: torch.Tensor) -> torch.Tensor:
        """
        Performs NPR synthesis filter bank to reconstruct signals.

        Args:
            y (torch.Tensor): A 4D input tensor of complex channel data from the
                              analysis bank, with shape [batch, array_size, N, M_blocks].

        Returns:
            torch.Tensor: A 3D tensor of the reconstructed real-valued signals,
                          with shape [batch, array_size, time_samples].
        """
        # Ensure input tensor is on the correct device
        if y.device != self.device:
            y = y.to(self.device)

        batch_size, array_size, num_channels, M_blocks = y.shape
        
        if num_channels != self.N:
            raise ValueError(f"Input channel dim ({num_channels}) must match N ({self.N}).")

        L_out = M_blocks * self.M

        # --- 1. De-interleave and FFT ---
        y_reshaped = y.reshape(batch_size, array_size, self.M, 2, M_blocks).permute(0, 1, 3, 2, 4)
        x1_poly = torch.fft.fft(y_reshaped[:, :, 0, :, :], n=self.M, dim=-2) * self.M
        x2_poly = torch.fft.fft(y_reshaped[:, :, 1, :, :], n=self.M, dim=-2) * self.M

        # --- 2. Filtering ---
        x1_conv_in = x1_poly.reshape(batch_size * array_size, self.M, M_blocks)
        x2_conv_in = x2_poly.reshape(batch_size * array_size, self.M, M_blocks)

        x1_padded_conv = F.pad(x1_conv_in, (self.conv_padding, 0))
        x2_padded_conv = F.pad(x2_conv_in, (self.conv_padding, 0))

        x1_filtered_flat = F.conv1d(x1_padded_conv, self.synthesis_weights.to(x1_padded_conv.dtype), groups=self.M)
        x2_filtered_flat = F.conv1d(x2_padded_conv, self.synthesis_weights.to(x2_padded_conv.dtype), groups=self.M)

        x1_filtered = x1_filtered_flat.reshape(batch_size, array_size, self.M, M_blocks)
        x2_filtered = x2_filtered_flat.reshape(batch_size, array_size, self.M, M_blocks)

        # --- 3. Reconstruct Time Series ---
        x1_timeseries = x1_filtered.transpose(-2, -1).reshape(batch_size, array_size, L_out)
        x2_timeseries = x2_filtered.transpose(-2, -1).reshape(batch_size, array_size, L_out)

        # --- 4. Frequency Demodulation & Combination ---
        phi = torch.arange(L_out, device=self.device, dtype=torch.float32)
        phi = (phi % self.N) * (torch.pi / self.M)
        exp_neg_phi = torch.exp(-1j * phi)

        x2_demodulated = x2_timeseries * exp_neg_phi
        x_complex = x1_timeseries - x2_demodulated

        return x_complex

def get_separated_samples(
    B: int, K: int, range: List[float], min_sep: float, device: str = 'cpu', seed: int = 0) -> torch.Tensor:
    """
    Generates B batches of K random samples with a minimum separation constraint.

    This is achieved by sampling in a transformed, compressed space and then
    deterministically adding the minimum separation offsets.

    Args:
        B (int): The number of vectors to generate (batch size).
        K (int): The number of samples per vector.
        min_val (float): The minimum value of the sampling range.
        max_val (float): The maximum value of the sampling range.
        min_sep (float): The minimum required separation between any two samples.

    Returns:
        torch.Tensor: A tensor of shape (B, K) containing the samples. The
                      samples in each row are randomly ordered.
    """
    np.random.seed(seed)  
    # 1. Feasibility Check
    # The total range must accommodate K points with K-1 minimum separations.
    max_val = range[1]
    min_val = range[0]


    required_range = (K - 1) * min_sep
    available_range = max_val - min_val
    if required_range > available_range:
        raise ValueError(
            f"Cannot fit {K} samples with min_sep={min_sep} in the range "
            f"[{min_val}, {max_val}]. Required range for separations is "
            f"{required_range}, but available range is only {available_range}."
        )

    # We generate K sorted numbers in a smaller range, then add separations.
    x_max = max_val - required_range

    # Uses torch.rand for values in [0, 1) then scales and shifts.
    base_samples = torch.rand(B, K, device=device) * (x_max - min_val) + min_val

    sorted_samples, _ = torch.sort(base_samples, dim=-1)

    # Creates a tensor [0, min_sep, 2*min_sep, ..., (K-1)*min_sep]
    offsets = torch.arange(K, device=device, dtype=torch.float32) * min_sep
    # `offsets` (shape K,) is broadcasted to (B, K) and added.
    final_samples_sorted = sorted_samples + offsets

    # Generate random indices to gather from the sorted final samples.
    rand_indices = torch.argsort(torch.rand(B, K, device=device), dim=-1)
    final_samples_shuffled = torch.gather(final_samples_sorted, 1, rand_indices)
    
    return final_samples_shuffled


if __name__ == '__main__':
    # --- Example Usage ---
    # Parameters
    BATCH_SIZE = 4
    ARRAY_SIZE = 10
    N_CHANNELS = 256
    L_TAPS = 64
    M = 8192
    TIME_SAMPLES = N_CHANNELS * M
    DEBUG = True
    
    # Check for GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    npr_filter_bank = NPR(N=N_CHANNELS, L=L_TAPS, device=device)
    print(f"NPR class instantiated with N={N_CHANNELS}, L={L_TAPS}")
    print(f"Coefficient shape: {npr_filter_bank.coeff.shape}")


    x_original = torch.randn(BATCH_SIZE, ARRAY_SIZE, TIME_SAMPLES, device=device)
    if DEBUG:
        data = loadmat("x.mat")
        x_original = torch.from_numpy(data["x"]).to(torch.complex128).unsqueeze(0)
    

    print(f"\nOriginal signal shape: {x_original.shape}")

   
    print("\n--- Running Analysis ---")
    y_channels = npr_filter_bank.analyze(x_original)
    print(f"Analyzed (channel) shape: {y_channels.shape}")
    print(f"Analyzed data type: {y_channels.dtype}")

   
    print("\n--- Running Synthesis ---")
    x_reconstructed = npr_filter_bank.synthesize(y_channels)
    print(f"Reconstructed signal shape: {x_reconstructed.shape}")

    # Verify the reconstruction
    # The reconstructed signal should be very close to the original.
    # We need to trim the reconstructed signal to match the original length.
    original_len = x_original.shape[-1]
    
    delay = N_CHANNELS * (L_TAPS - 1) // 2

    x_reconstructed_trimmed = x_reconstructed[..., delay:]
    x_original_trimmed = x_original[..., :x_reconstructed_trimmed.shape[-1]]
    
    reconstruction_error = 20 * torch.log10(torch.linalg.norm((x_original_trimmed - x_reconstructed_trimmed))/torch.linalg.norm(x_original_trimmed))
    print(f"\nReconstruction MSE: {reconstruction_error.item()}")

    
    print("\n--- Testing with non-ideal signal length ---")
    TIME_SAMPLES_2 = N_CHANNELS * L_TAPS * 3
    x_original_2 = torch.randn(BATCH_SIZE, ARRAY_SIZE, TIME_SAMPLES_2, device=device)
    print(f"Original signal shape: {x_original_2.shape}")
    
    y_channels_2 = npr_filter_bank.analyze(x_original_2)
    print(f"Analyzed (channel) shape: {y_channels_2.shape}")
    
    x_reconstructed_2 = npr_filter_bank.synthesize(y_channels_2)
    print(f"Reconstructed signal shape: {x_reconstructed_2.shape}")
    
    x_reconstructed_trimmed_2 = x_reconstructed_2[..., delay:]
    x_original_2_trimmed = x_original_2[..., :x_reconstructed_trimmed_2.shape[-1]]
    reconstruction_error_2 = 10*torch.log10(torch.linalg.norm((x_original_2_trimmed - x_reconstructed_trimmed_2))/torch.linalg.norm(x_original_2_trimmed))
    print(f"Reconstruction MSE for non-ideal length: {reconstruction_error_2.item():.4e}")

