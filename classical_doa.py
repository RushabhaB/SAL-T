import torch
import numpy as np
from scipy.signal import find_peaks
import scipy.constants

# Speed of light constant
SPEED_OF_LIGHT = scipy.constants.c

class WidebandClassicalDOAEstimator:
    """
    A class to estimate Direction-of-Arrival (DoA) for wideband signals using
    different subspace-based methods like TOPS and ISSM.
    """
    def __init__(self, n_sensors: int, d: float, f_sample: float, f_center: float, 
                 n_subbands: int, grid_spacing_deg: float, device: str = 'cpu'):
        """
        Initializes the estimator and pre-computes the array manifold.

        Args:
            n_sensors (int): Number of antenna elements.
            d (float): Spacing between elements in meters.
            f_sample (float): Sampling frequency in Hz.
            f_center (float): Center frequency in Hz.
            n_subbands (int): Number of frequency bins (subbands).
            angle_grid_rad (np.ndarray): Grid of angles in radians to search over.
            device (str): Device for computation ('cpu' or 'cuda').
        """
        self.n_sensors = n_sensors
        self.d = d
        self.f_sample = f_sample
        self.f_center = f_center
        self.n_subbands = n_subbands
        grid_spacing = grid_spacing_deg * np.pi / 180.0
        self.angle_grid_rad = np.arange(-np.pi/2, np.pi/2, grid_spacing)
        self.device = device

        print("Initializing DOA Estimator and pre-computing steering vectors...")
        # Pre-compute the full array manifold (steering vectors) for efficiency
        self.steering_vectors = self._compute_steering_vectors()
        print("✅ Estimator ready.")

    def _compute_steering_vectors(self) -> torch.Tensor:
        """Computes and stores steering vectors for the entire angle and frequency grid."""
        baseband_freqs = torch.linspace(-self.f_sample / 2, self.f_sample / 2, self.n_subbands, device=self.device)
        absolute_freqs = baseband_freqs + self.f_center
        
        pos = torch.arange(self.n_sensors, device=self.device).unsqueeze(0).unsqueeze(0)
        angle_grid_torch = torch.from_numpy(self.angle_grid_rad).to(self.device)
        
        # This is the core steering vector formula: a(φ, f) = exp(-j*2*π*f*d*sin(φ)*n/c)
        exponent = -2j * torch.pi * absolute_freqs.unsqueeze(1).unsqueeze(2) * self.d * \
                   pos * torch.sin(angle_grid_torch).unsqueeze(0).unsqueeze(-1) / SPEED_OF_LIGHT
        
        # Shape: (N_freq, N_angles, N_sensors, 1)
        return torch.exp(exponent).unsqueeze(-1)

    def _compute_signal_subspaces(self, Y_freq: torch.Tensor, n_src: int) -> list:
        """
        A general method to compute the covariance and its signal subspace for each frequency bin.
        
        Args:
            Y_freq (torch.Tensor): Frequency-domain data for one example.
                                   Shape: (N_sensors, N_subbands, N_snapshots).
            n_src (int): The number of sources.

        Returns:
            list[torch.Tensor]: A list of signal subspace matrices (E_s_k).
        """
        _, _, N_snapshots = Y_freq.shape
        signal_subspaces = []
        for k in range(self.n_subbands):
            Y_k = Y_freq[:, k, :]
            R_k = (Y_k @ Y_k.T.conj()) / N_snapshots
            _, eigenvectors = torch.linalg.eigh(R_k)
            E_s_k = eigenvectors[:, -n_src:]
            signal_subspaces.append(E_s_k)
        return signal_subspaces

    def _estimate_issm(self, signal_subspaces: list) -> np.ndarray:
        """Incoherent averaging method (TOPS)."""
        spectrum = torch.zeros(len(self.angle_grid_rad), device=self.device)
        for angle_idx in range(len(self.angle_grid_rad)):
            cost = 0.0
            for k in range(self.n_subbands):
                a_k = self.steering_vectors[k, angle_idx]
                E_s_k = signal_subspaces[k]
                projection = E_s_k @ E_s_k.T.conj() @ a_k
                cost += torch.linalg.norm(projection)**2
            spectrum[angle_idx] = cost
        return spectrum.cpu().numpy()

    def _estimate_tops(self, signal_subspaces: list) -> np.ndarray:
        """Coherent subspace method (ISSM)."""
        spectrum = torch.zeros(len(self.angle_grid_rad), device=self.device)
        for angle_idx in range(len(self.angle_grid_rad)):
            projected_vectors = []
            for k in range(self.n_subbands):
                a_k = self.steering_vectors[k, angle_idx]
                E_s_k = signal_subspaces[k]
                b_k_raw = E_s_k.T.conj() @ a_k
                b_k = b_k_raw / torch.linalg.norm(b_k_raw)
                projected_vectors.append(b_k)
            
            D_phi = torch.cat(projected_vectors, dim=1)
            _, S, _ = torch.linalg.svd(D_phi)
            spectrum[angle_idx] = 1.0 / (S[-1] + 1e-9)
        return spectrum.cpu().numpy()

    def estimate(self, Y_freq_batch: torch.Tensor, n_src_batch: torch.Tensor, method: str = 'issm'):
        """
        Performs DoA estimation on a batch of data using the specified method.

        Args:
            Y_freq_batch (torch.Tensor): Batch of frequency-domain data.
            n_src_batch (torch.Tensor): Number of sources for each example.
            method (str): The algorithm to use: 'tops', 'issm', or 'all'.

        Returns:
            dict: A dictionary containing the estimated angles and spatial spectra.
        """
        Y_freq_batch = Y_freq_batch.to(self.device)
        batch_size = Y_freq_batch.shape[0]

        results = {'tops': {'angles': [], 'spectra': []}, 'issm': {'angles': [], 'spectra': []}}
        
        methods_to_run = []
        if method.lower() == 'all':
            methods_to_run = ['tops', 'issm']
        elif method.lower() in ['tops', 'issm']:
            methods_to_run = [method.lower()]
        else:
            raise ValueError("Method must be 'tops', 'issm', or 'all'.")

        for i in range(batch_size):
            print(f"\nProcessing example {i+1}/{batch_size}...")
            n_src = n_src_batch[i].item()
            
            # This is the general method that computes the covariance and subspaces
            signal_subspaces = self._compute_signal_subspaces(Y_freq_batch[i], n_src)
            
            for alg in methods_to_run:
                print(f"  > Running {alg.upper()} algorithm...")
                if alg == 'tops':
                    spectrum = self._estimate_tops(signal_subspaces)
                else: # alg == 'issm'
                    spectrum = self._estimate_issm(signal_subspaces)
                
                spectrum /= np.max(spectrum)
                
                # Find peaks to get final angle estimates
                peaks, _ = find_peaks(spectrum, height=0.5, distance=5)
                peak_heights = spectrum[peaks]
                top_peak_indices = peaks[np.argsort(peak_heights)[-n_src:]]
                estimated_angles_rad = self.angle_grid_rad[sorted(top_peak_indices)]

                results[alg]['spectra'].append(spectrum)
                results[alg]['angles'].append(estimated_angles_rad)
        
        if method.lower() != 'all':
            return results[method.lower()]
            
        return results