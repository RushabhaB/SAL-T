import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT
import math
from scipy.signal import find_peaks

class ASF_SBL(nn.Module):
    """
    Implements the Multi-Measurement Vector (MMV) version of the ASF-SBL 
    algorithm for multi-snapshot Direction of Arrival (DOA) estimation.
    """
    def __init__(self,
                 n_sensors: int,
                 n_subbands: int,
                 d: float,
                 f_sample: float,
                 f_center: float,
                 angle_range: tuple,
                 grid_spacing: float,
                 T_max: int = 20,
                 err_threshold: float = 1e-5):
        super().__init__()
        
        self.n_sensors, self.n_subbands = n_sensors, n_subbands
        self.d, self.f_sample, self.f_center = d, f_sample, f_center
        self.angle_min_deg, self.angle_max_deg = angle_range
        self.grid_spacing = grid_spacing
        self.T_max, self.err_threshold = T_max, err_threshold

        self.e, self.h, self.c, self.d_hyper = 1.0, 4.0, 1e-4, 1e-4
        self.eta, self.nu, self.a, self.b = 0.5, 0.5, 1e-4, 1e-4
        self.initial_alpha_0, self.s_thresh = 1e-3, 0.4

        self.angle_grid_deg = np.arange(self.angle_min_deg, self.angle_max_deg + self.grid_spacing, self.grid_spacing)
        self.angle_grid_rad = np.deg2rad(self.angle_grid_deg)
        self.L = len(self.angle_grid_rad)
        self.register_buffer('Phi_f', self._create_steering_vectors())

    def _create_steering_vectors(self) -> torch.Tensor:
        baseband_freqs = torch.fft.fftshift(torch.fft.fftfreq(self.n_subbands, d=1.0/self.f_sample))
        absolute_freqs = baseband_freqs + self.f_center
        
        freqs_b = absolute_freqs.view(self.n_subbands, 1, 1)
        pos_b = torch.arange(self.n_sensors).view(1, 1, self.n_sensors)
        sin_angles_b = torch.sin(torch.from_numpy(self.angle_grid_rad)).view(1, self.L, 1)

        exponent = (1j * 2 * np.pi * self.d / SPEED_OF_LIGHT) * freqs_b * pos_b * sin_angles_b
        return torch.exp(exponent).permute(0, 2, 1).to(torch.cfloat)

    def forward(self, Y: torch.Tensor, K: int, min_user_separation_rad: float) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, F, T = Y.shape
        L, device = self.L, Y.device
        y_f = Y.permute(0, 2, 1, 3) # Permute to (B, F, M, T)

        Phi_f_batched = self.Phi_f.unsqueeze(0).expand(B, -1, -1, -1)
        alpha_0 = torch.full((B, 1), self.initial_alpha_0, device=device)
        V = torch.ones(B, L, F, device=device)
        S = torch.ones(B, L, F, device=device)
        # X_mu (signal estimate) will now have a snapshot dimension T
        X_mu = torch.zeros(B, F, L, T, dtype=torch.cfloat, device=device)
        t, err = 0, float('inf')

        while err > self.err_threshold and t < self.T_max:
            X_mu_prev = X_mu.clone()
            v, nu = self._update_v_eta(S, self.eta, self.nu)
            lambda_diag = self._compute_lambda_diagonal(V, nu, v)
            
            X_mu, Sigma_xf = self._compute_mu_sigma(alpha_0, Phi_f_batched, y_f, lambda_diag)
            alpha_0 = self._update_alpha_0(self.a, self.b, y_f, Phi_f_batched, X_mu, Sigma_xf, T)
            V = self._update_V(self.c, self.d_hyper, X_mu, Sigma_xf, T)
            
            # Permute X_mu to (B, L, F, T) for hyperparameter updates
            X_mu_permuted = X_mu.permute(0, 2, 1, 3) 
            ln_gamma, ln_one_minus_gamma = self._compute_ln_gamma(S, X_mu_permuted)
            S = self._update_S(ln_gamma, ln_one_minus_gamma, self.s_thresh)
            
            norm_diff = torch.linalg.norm(X_mu - X_mu_prev)
            norm_prev = torch.linalg.norm(X_mu_prev)
            err = norm_diff / norm_prev if norm_prev > 1e-8 else norm_diff
            t += 1
            
        estimated_angles = self.estimate_angles(X_mu, K, min_user_separation_rad)
        return X_mu, estimated_angles
    
    def estimate_angles(self, X_estimate: torch.Tensor, K: int, min_user_separation_rad: float) -> torch.Tensor:
        # X_estimate shape is (B, F, L, T)
        min_sep_deg = np.rad2deg(min_user_separation_rad)
        min_points_separation = math.ceil(min_sep_deg / self.grid_spacing)

        spatial_spectrum = torch.sum(torch.abs(X_estimate), dim=(1, 3)) # Sum over F and T
        
        spatial_spectrum_np = spatial_spectrum.detach().cpu().numpy()
        all_batch_angles = []
        for b in range(spatial_spectrum.shape[0]):
            spectrum_b = spatial_spectrum_np[b]
            peaks, _ = find_peaks(spectrum_b, distance=min_points_separation)

            if len(peaks) == 0:
                estimated_angles_deg = np.full(K, np.nan)
            else:
                peak_heights = spectrum_b[peaks]
                sorted_indices_of_heights = np.argsort(peak_heights)[::-1]
                sorted_peaks = peaks[sorted_indices_of_heights]
                
                num_peaks_to_take = min(K, len(sorted_peaks))
                top_peaks = sorted_peaks[:num_peaks_to_take]

                estimated_angles_deg = self.angle_grid_deg[top_peaks]
                estimated_angles_deg = np.sort(estimated_angles_deg)

                if len(estimated_angles_deg) < K:
                    padding = np.full(K - len(estimated_angles_deg), np.nan)
                    estimated_angles_deg = np.concatenate([estimated_angles_deg, padding])
            
            all_batch_angles.append(estimated_angles_deg)
        
        final_angles_rad = np.deg2rad(np.array(all_batch_angles))
        return torch.from_numpy(final_angles_rad).to(X_estimate.device, dtype=torch.float)

    def _compute_mu_sigma(self, alpha_0, Phi_f, y_f, Lambda_diag_values):
        Lambda_inv = torch.diag_embed(torch.reciprocal(Lambda_diag_values.permute(0, 2, 1)))
        Phi_f_H = Phi_f.mH
        
        alpha_0_inv = torch.reciprocal(alpha_0.unsqueeze(-1).unsqueeze(-1))
        M2 = torch.matmul(Phi_f_H, Phi_f) + alpha_0_inv * Lambda_inv
        M2_inv = torch.linalg.inv(M2)
        
        Phi_H_y = torch.matmul(Phi_f_H, y_f)
        mu_xf = torch.matmul(M2_inv, Phi_H_y)

        Sigma_xf = alpha_0_inv * M2_inv
        return mu_xf, Sigma_xf

    def _update_alpha_0(self, a, b, y_f, Phi_f, mu_xf, Sigma_xf, T):
        B, F, M, L = Phi_f.shape
        numerator = 2 * (a - 1) + F * M 

        pred_y = torch.matmul(Phi_f, mu_xf) # pred_y shape: (B, F, M, T)
        residual = y_f - pred_y
        term1 = 1/T * torch.sum(torch.abs(residual)**2, dim=(2, 3)) # Sums over M and T
        
        matrix_for_trace = torch.matmul(Phi_f.mH @ Phi_f, Sigma_xf)
        term2 = torch.einsum('bfii->bf', matrix_for_trace).real
        
        sum_over_f = torch.sum(term1 +  term2, dim=1)
        denominator = 2 * b + sum_over_f
        est = (numerator / (denominator + 1e-8)).unsqueeze(1)
        return est
    
    def _update_V(self, c, d, mu_xf, Sigma_xf, T):
        
        # mu_xf shape is (B, F, L, T)
        mu_power = 1/T * torch.sum(torch.abs(mu_xf)**2, dim=-1) # Sum over T -> (B, F, L)
        
        Sigma_diag = torch.diagonal(Sigma_xf, offset=0, dim1=-2, dim2=-1).real
        
        # Pool evidence from all snapshots
        h_temp = mu_power +  Sigma_diag 
        h = h_temp.permute(0, 2, 1) # Shape (B, L, F)
        
        h_padded = F.pad(h, (1, 1, 1, 1), mode='constant', value=0)
        h_l_neighbors = h_padded[:, :-2, 1:-1] + h_padded[:, 2:, 1:-1]
        h_f_neighbors = h_padded[:, 1:-1, :-2] + h_padded[:, 1:-1, 2:]
        
        Sigma_V = h + h_l_neighbors + h_f_neighbors # Simplified from original, check paper if different
        numerator = 2 * (c - 1) + 5 
        denominator = 2 * d + Sigma_V
        return numerator / (denominator + 1e-8)

    def _compute_ln_gamma(self, S_hat, X_hat_T):
        # X_hat_T shape is (B, L, F, T)
        X_hat = torch.mean(torch.abs(X_hat_T), dim=-1) # Average over T -> (B, L, F)

        X_padded = F.pad(X_hat, (0, 0, 1, 1), mode='constant', value=0)
        X_neighbors = X_padded[:, :-2, :] + X_padded[:, 1:-1, :] + X_padded[:, 2:, :]
        l0_norm = (X_neighbors > 1e-6).float() # Use a threshold for robustness
        l0_term = X_hat * l0_norm
        
        e_hat_gamma = S_hat + self.e + l0_term
        h_hat_gamma = 1.0 - S_hat + self.h - l0_term
        e_hat_gamma_stable = F.relu(e_hat_gamma) + 1e-8
        h_hat_gamma_stable = F.relu(h_hat_gamma) + 1e-8
        psi_sum = torch.digamma(e_hat_gamma_stable + h_hat_gamma_stable)
        ln_gamma = torch.digamma(e_hat_gamma_stable) - psi_sum
        ln_one_minus_gamma = torch.digamma(h_hat_gamma_stable) - psi_sum
        return ln_gamma, ln_one_minus_gamma

    def _compute_lambda_diagonal(self, V, nu, v):
        V_padded = F.pad(V, (1, 1, 1, 1), mode='constant', value=0)
        term1 = V
        term2 = nu * (V_padded[:, :-2, 1:-1] + V_padded[:, 2:, 1:-1])
        term3 = v * (V_padded[:, 1:-1, :-2] + V_padded[:, 1:-1, 2:])
        return torch.reciprocal(term1 + term2 + term3 + 1e-8)

    def _update_S(self, ln_gamma, ln_one_minus_gamma, thresh):
        S_prob = 1 / (1 + torch.exp(ln_one_minus_gamma - ln_gamma))
        S_new = torch.zeros_like(S_prob)
        S_new[S_prob > thresh] = 1
        return S_new

    def _update_v_eta(self, S, eta, nu):
        S_padded_L = F.pad(S, (0, 0, 1, 1))
        P_nu = (S * S_padded_L[:, :-2, :] + (1-S) * (1-S_padded_L[:, :-2, :]) +
                S * S_padded_L[:, 2:, :] + (1-S) * (1-S_padded_L[:, 2:, :]))
        mu_nu = torch.where(P_nu == 2, nu, torch.where(P_nu == 1, nu / 5.0, 0.0))
        
        S_padded_F = F.pad(S, (1, 1))
        P_eta = (S * S_padded_F[:, :, :-2] + (1-S) * (1-S_padded_F[:, :, :-2]) +
                 S * S_padded_F[:, :, 2:] + (1-S) * (1-S_padded_F[:, :, 2:]))
        mu_eta = torch.where(P_eta == 2, eta, torch.where(P_eta == 1, eta / 5.0, 0.0))
        return mu_eta, mu_nu
    

if __name__ == '__main__':
    
    BATCH_SIZE = 2
    N_SENSORS = 10      # M (Number of antenna elements)
    N_SUBBANDS = 32     # F (Number of frequency subbands)
    N_SNAPSHOTS = 50    # T (Number of snapshots per subband)
    D_SPACING = 0.05    # 5 cm antenna spacing
    FS = 1e7            # 10 MHz sampling frequency
    FC = 3.5e9          # 3.5 GHz center frequency
    ANGLE_RANGE = (-60, 60) # Degrees
    GRID_SPACING = 1.0  # 1 degree grid resolution
    NUM_SOURCES = 3     # K (Number of sources to find)
    MIN_SEPARATION_DEG = 20.0 # Minimum separation between sources in degrees

    # --- 2. Instantiate the ASF-SBL Model ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # The __init__ signature matches the latest MMV version
    asf_sbl_model = ASF_SBL(
        n_sensors=N_SENSORS,
        n_subbands=N_SUBBANDS,
        d=D_SPACING,
        f_sample=FS,
        f_center=FC,
        angle_range=ANGLE_RANGE,
        grid_spacing=GRID_SPACING,
        T_max=150,
        err_threshold=1e-5
    ).to(device)

    print(f"Model Initialized. Grid size (L): {asf_sbl_model.L}")
    print(f"Steering vector matrix Phi_f shape: {asf_sbl_model.Phi_f.shape}")

    # --- 3. Generate Synthetic Multi-Snapshot Measurement Data (Y) ---
    # The goal is to create Y with the shape (B, M, F, T)
    
    # Simulate sources at three different angles
    true_angles_deg = [-35, -10, 15.0]
    assert len(true_angles_deg) == NUM_SOURCES, "Number of true angles must match NUM_SOURCES"
    
    # Find the grid indices corresponding to these true angles
    true_indices = [np.abs(asf_sbl_model.angle_grid_deg - angle).argmin() for angle in true_angles_deg]
    
    # A_true is the steering matrix for the true source locations, shape (F, M, K)
    A_true = asf_sbl_model.Phi_f[:, :, true_indices].to(device)

    # Create random complex source signals for each snapshot, shape (B, F, K, T)
    S_true = torch.randn(BATCH_SIZE, N_SUBBANDS, NUM_SOURCES, N_SNAPSHOTS, dtype=torch.cfloat, device=device)

    # Generate the clean measurements Y = A * S
    # This requires broadcasting A_true to the batch dimension
    # (1, F, M, K) @ (B, F, K, T) -> (B, F, M, T)
    Y_clean_internal_format = torch.matmul(A_true.unsqueeze(0), S_true)

    # Permute to the user-facing shape (B, M, F, T)
    Y_clean = Y_clean_internal_format.permute(0, 2, 1, 3)
    
    # Add complex Gaussian noise
    snr_db = -20
    signal_power = torch.mean(torch.abs(Y_clean)**2)
    noise_power = signal_power / (10**(snr_db / 10))
    
    noise = (torch.randn_like(Y_clean) * torch.sqrt(noise_power / 2) +
             1j * torch.randn_like(Y_clean) * torch.sqrt(noise_power / 2))
    
    Y_meas = Y_clean + noise
    print(f"Generated synthetic measurement Y_meas with shape: {Y_meas.shape}")

    # --- 4. Run the Forward Pass on the MMV Data ---
    # The forward pass now requires Y, K, and the minimum separation in radians
    min_sep_rad = np.deg2rad(MIN_SEPARATION_DEG)
    X_estimate, estimated_angles_rad = asf_sbl_model.forward(Y_meas, K=NUM_SOURCES, min_user_separation_rad=min_sep_rad)

    # --- 5. Analyze and Print the Results ---
    print(f"\nOutput estimate map shape: {X_estimate.shape}")
    print(f"Final estimated angles shape: {estimated_angles_rad.shape}")
    
    # Convert estimated angles from radians back to degrees for easy comparison
    estimated_angles_deg = np.rad2deg(estimated_angles_rad.detach().cpu().numpy())

    for b in range(BATCH_SIZE):
        print(f"\n--- Results for Batch Item {b} ---")
        print(f"True Angles:          {np.sort(true_angles_deg)} degrees")
        print(f"Estimated Angles:     {np.round(np.sort(estimated_angles_deg[b]), 2)} degrees")