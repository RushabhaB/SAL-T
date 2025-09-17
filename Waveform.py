import torch.nn.functional as F # Make sure to have this import at the top of data.py
import torch
from abc import ABC, abstractmethod
from typing import Optional
from utils import NPR
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any



class Waveform(ABC):
    """
    Abstract base class for all waveform types.
    It defines the common interface for generating waveform samples.
    """
    _f_sample: Optional[float] = None

    @classmethod
    def set_system_f_sample(cls, f_sample: float):
        """
        Sets the sampling frequency for ALL waveform classes.
        This must be called once before creating any waveform objects.
        """
        if cls._f_sample is not None:
            print(f"Warning: System f_sample is being changed from {cls._f_sample} to {f_sample}")
        cls._f_sample = f_sample

    def __init__(self, device: str = 'cpu'):
        if Waveform._f_sample is None:
            raise ValueError("Waveform.set_system_f_sample(f_sample) must be called before creating any Waveform objects.")
        # Each instance gets its f_sample from the class variable
        self.f_sample = Waveform._f_sample
        self.device = device
    def __init__(self, device: str = 'cpu',f_sample: float = 2e9):
        self.device = device
        self.f_sample = f_sample

    @abstractmethod
    def generate(self, num_samples: int, batch_size: Optional[int] = None) -> torch.Tensor:
        """
        Generates the complex baseband waveform.

        Args:
            num_samples (int): The number of samples to generate.
            f_sample (float): The sampling frequency in Hz.

        Returns:
            torch.Tensor: A 1D tensor of complex-valued samples of shape [num_samples].
        """
        pass

class LFMWaveform(Waveform):
    """
    Generates a Linear Frequency Modulated (LFM) chirp waveform with a random
    bandwidth and random frequency shift.
    """
    def __init__(self, min_bandwidth: float, max_bandwidth: float, device: str = 'cpu'):
        super().__init__(device)
        if not 0 < min_bandwidth <= max_bandwidth:
            raise ValueError("Bandwidths must be positive and min_bandwidth must be <= max_bandwidth.")
        if max_bandwidth >= self.f_sample:
            raise ValueError("Maximum bandwidth must be smaller than the sampling frequency.")
        
        self.max_bandwidth = max_bandwidth
        self.min_bandwidth = min_bandwidth

    def generate(self, num_samples: int, batch_size: Optional[int] = None) -> torch.Tensor:
        is_batch = batch_size is not None
        current_batch_size = batch_size if is_batch else 1
        if current_batch_size == 0:
            return torch.empty(0, num_samples, dtype=torch.complex64, device=self.device)

        # 1. Create time vector
        t = torch.arange(num_samples, device=self.device) / self.f_sample
        duration = num_samples / self.f_sample
        
        # 2. Sample bandwidth uniformly and calculate chirp rate
        self.bandwidths = self.min_bandwidth + torch.rand(current_batch_size, device=self.device) * (self.max_bandwidth - self.min_bandwidth)
        chirp_rates = self.bandwidths / duration

        # 3. Generate baseband LFM waveform (centered at DC)
        # Phase = 2*pi * (start_freq * t + 0.5 * chirp_rate * t^2)
        # Here, start_freq is -bandwidth/2
        t_r = t.unsqueeze(0)
        bandwidths_r = self.bandwidths.unsqueeze(1)
        chirp_rates_r = chirp_rates.unsqueeze(1)

        baseband_phase = 2 * torch.pi * ((-bandwidths_r / 2) * t_r + 0.5 * chirp_rates_r * t_r**2)
        baseband_lfm = torch.exp(1j * baseband_phase)

        # 4. Sample frequency shift uniformly
        nyquist = self.f_sample / 2
        max_shifts = nyquist - (self.bandwidths / 2)
        min_shifts = -max_shifts
        self.shifts = min_shifts + torch.rand(current_batch_size, device=self.device) * (max_shifts - min_shifts)

        # 5. Apply frequency shift
        shift_exp = torch.exp(-1j * 2 * torch.pi * self.shifts.unsqueeze(1) * t_r)
        shifted_lfm = (baseband_lfm * shift_exp).to(torch.complex64)

        scaling = (torch.linalg.norm(shifted_lfm, ord=2, dim=1, keepdim=True)) / np.sqrt(num_samples) 
        shifted_lfm = shifted_lfm / scaling # Ensures signal has unit power

        return shifted_lfm if is_batch else shifted_lfm.squeeze(0)

class ShiftedGaussianNoiseWaveform(Waveform):
    """
    Generates a band-limited and frequency-shifted Gaussian noise signal.
    """
    def __init__(self, min_bandwidth: float, max_bandwidth: float, filter_length: int = 64, device: str = 'cpu'):
        super().__init__(device)
        if not 0 < min_bandwidth <= max_bandwidth:
            raise ValueError("Bandwidths must be positive and min_bandwidth must be <= max_bandwidth.")
        if max_bandwidth > self.f_sample/2:
            raise ValueError("Bandwidth should be smaller than half of the sampling frequency.")
        if filter_length % 2 == 0:
            # For a Type 1 FIR filter, an odd length is often easier to work with (clear center tap)
            filter_length += 1
        self.min_bandwidth = min_bandwidth
        self.max_bandwidth = max_bandwidth
        self.filter_length = filter_length

    def generate(self, num_samples: int, batch_size: Optional[int] = None) -> torch.Tensor:
        """Generates a single or batch of shifted, band-limited noise signals."""
        is_batch = batch_size is not None
        current_batch_size = batch_size if is_batch else 1

        # 1. Randomly sample bandwidths for the entire batch
        self.bandwidths = self.min_bandwidth + torch.rand(current_batch_size, device=self.device) * (self.max_bandwidth - self.min_bandwidth)

        # 2. Design low-pass filters in a fully vectorized way
        # Normalized cutoff frequency for each filter
        norm_cutoff_freqs = (self.bandwidths / 2) / (self.f_sample) # Shape: [batch_size]
        
        # Create filter taps indices (n) and a window
        n = torch.arange(self.filter_length, device=self.device) - (self.filter_length - 1) // 2
        window = torch.hamming_window(self.filter_length, device=self.device)
        
        # Use broadcasting to create all filter coefficients at once
        # Argument for sinc is pi * x, so we use 2 * fc * n for sin(2*pi*fc*n)/(pi*n)
        sinc_arg = 2 * norm_cutoff_freqs.unsqueeze(1) * n.unsqueeze(0)
        filters = torch.sinc(sinc_arg) * window # Shape: [batch_size, filter_length]
        
        # Normalize filter gain
        filters /= torch.linalg.norm(filters, ord=2, dim=1, keepdim=True)
        
        # 3. Generate white noise and apply the filters
        # The convolution requires extra samples to account for the filter length
        noise_samples = num_samples + self.filter_length - 1
        white_noise = torch.randn(1,current_batch_size, noise_samples, device=self.device)
        
        # Use grouped convolution to apply a different filter to each noise signal
        # Reshape filters to (out_channels, in_channels/groups, W) -> (batch, 1, filter_len)
        band_limited_noise = F.conv1d(
            white_noise,
            filters.unsqueeze(1),
            padding='valid',
            groups=current_batch_size
        ).squeeze(0) # Shape: [batch_size, num_samples]

        # 4. Sample frequency shifts for the batch
        nyquist = self.f_sample / 2
        max_shifts = nyquist - (self.bandwidths / 2)
        min_shifts = -max_shifts
        self.shifts = min_shifts + torch.rand(current_batch_size, device=self.device) * (max_shifts - min_shifts)
        

        # 5. Apply the frequency shifts in a vectorized way
        t = torch.arange(num_samples, device=self.device) / self.f_sample
        
        # Broadcasting to create the complex exponential for all signals
        shift_exp = torch.exp(-1j * 2 * torch.pi * self.shifts.unsqueeze(1) * t.unsqueeze(0))
        
        shifted_signals = (band_limited_noise * shift_exp).to(torch.complex64)
        scaling = (torch.linalg.norm(shifted_signals, ord=2, dim=1, keepdim=True)) / np.sqrt(num_samples) 
        shifted_signals = shifted_signals / scaling # Ensures signal has unit power
        
        return shifted_signals if is_batch else shifted_signals.squeeze(0)

def plot_npr_spectrograms(waveforms: torch.Tensor, f_sample: float, npr: NPR, bandwidths: torch.Tensor = None, shifts: torch.Tensor=None, num_to_plot: int = 10):
    """
    Analyzes waveforms with an NPR filter bank and plots the resulting frequency content.
    """
    print(f"Analyzing and plotting frequency content for {num_to_plot} examples using NPR...")
    
    num_to_plot = min(num_to_plot, waveforms.shape[0])
    
    # Analyze the whole batch at once
    freq_domain_data = torch.fft.fftshift(npr.analyze(waveforms.unsqueeze(0)).squeeze(0),dim=-2)
    freq_domain_data = freq_domain_data[... , npr.L//2:]
    power_spectrum = torch.mean(torch.abs(freq_domain_data)**2, dim=2) # Average power over time snapshots

    fig, axes = plt.subplots(num_to_plot, 1, figsize=(12, 5 * num_to_plot))
    if num_to_plot == 1:
        axes = [axes]

    # Create the frequency axis for the plot, from -fs/2 to fs/2
    freq_axis_ghz = np.linspace(-f_sample / 2, f_sample / 2, npr.N, endpoint=False) / 1e9

    for i in range(num_to_plot):
        ax = axes[i]
        spectrum_np = power_spectrum[i].cpu().numpy()
        if not bandwidths is None:
            bw = bandwidths[i].item()
            shift = shifts[i].item()

            # Calculate the expected frequency range
            start_freq = shift - bw / 2
            end_freq = shift + bw / 2
        
        # Plot against the frequency axis in GHz
        ax.plot(freq_axis_ghz, 10 * np.log10(spectrum_np + 1e-12), marker='o', linestyle='-')
        
        if not bandwidths is None:
            # Draw vertical lines at the actual frequency values in GHz
            ax.axvline(x=start_freq / 1e9, color='r', linestyle='--', linewidth=2, label=f'Start: {start_freq/1e6:.2f} MHz')
            ax.axvline(x=end_freq / 1e9, color='r', linestyle='--', linewidth=2, label=f'End: {end_freq/1e6:.2f} MHz')
        
            ax.set_title(
                f'NPR Power Spectrum of Waveform {i+1}\n'
                f'Target BW: {bw/1e6:.2f} MHz | Target Shift: {shift/1e6:.2f} MHz'
            )
        else:
            ax.set_title(f'NPR Power Spectrum of Waveform {i+1}')

        # Update labels and limits
        ax.set_xlabel('Frequency (GHz)')
        ax.set_ylabel('Power (dB)')
        ax.grid(True, which='both', linestyle=':', linewidth=0.5)
        ax.legend()
        ax.set_xlim(freq_axis_ghz[0], freq_axis_ghz[-1])
    
    fig.tight_layout()
    plt.show()

    print("Plotting Figure 2: Time-Frequency Spectrogram (2D)...")
    fig2, axes2 = plt.subplots(num_to_plot, 1, figsize=(12, 5 * num_to_plot), squeeze=False)

    # Create the time axis for the spectrogram
    num_time_snapshots = freq_domain_data.shape[2]
    power_spectrogram_td = torch.abs(freq_domain_data)**2

    duration_ms = (waveforms.shape[1] / f_sample) * 1000 # Total duration in milliseconds
    time_axis_ms = np.linspace(0, duration_ms, num_time_snapshots)
    
    
    for i in range(num_to_plot):
        ax = axes2[i, 0]
        spectrogram_np = power_spectrogram_td[i].cpu().numpy()
        
        # Convert to dB scale for better visualization
        spectrogram_db = 10 * np.log10(spectrogram_np + 1e-12)
        
        # Use imshow to plot the 2D spectrogram
        im = ax.imshow(
            spectrogram_db,
            aspect='auto',
            origin='lower',
            extent=[time_axis_ms[0], time_axis_ms[-1], freq_axis_ghz[0], freq_axis_ghz[-1]]
        )
        
        # Add a colorbar
        fig2.colorbar(im, ax=ax, label='Power (dB)')

        title_str = f'Time-Frequency Spectrogram of Waveform {i+1}'
        if bandwidths is not None and shifts is not None:
            bw = bandwidths[i].item()
            shift = shifts[i].item()
            title_str += f'\nTarget BW: {bw/1e6:.2f} MHz | Target Shift: {shift/1e6:.2f} MHz'
        
        ax.set_title(title_str)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Frequency (GHz)')

    fig2.tight_layout()
    plt.show()
    
    


def waveform_factory(config: Dict[str, Any], device: str = 'cpu') -> Waveform:
    """
    Factory function to create a waveform object from a configuration dictionary.
    """
    waveform_type = config.get('type', '').lower()
    params = config.get('params', {})
    
    if waveform_type == 'shifted_gaussian':
        return ShiftedGaussianNoiseWaveform(device=device, **params)
    # Add other cases for other waveform types
    # elif waveform_type == 'lfm':
    #     return LFMWaveform(device=device, **params)
    elif waveform_type == 'lfm':
        return LFMWaveform(device=device, **params)
    else:
        # Default to the original CSCG noise if type is unknown or not specified
        # This requires a simple GaussianNoiseWaveform class to be defined
        class GaussianNoiseWaveform(Waveform):
            def generate(self, num_samples: int, batch_size: Optional[int] = None) -> torch.Tensor:
                shape = (batch_size, num_samples) if batch_size is not None else (num_samples,)
                return torch.randn(shape, dtype=torch.complex64, device=self.device)
        return GaussianNoiseWaveform(device=device)

if __name__ == "__main__":

    # 1. Define Test Parameters
    f_sample = 2e9
    num_samples = 256*8192 
    batch_size = 4
    min_bw = 100e6
    max_bw = 400e6
    filter_len = 129
    device = 'cpu'

    np.random.seed(42)
    torch.manual_seed(42)

    Waveform.set_system_f_sample(f_sample)
    
    # NPR parameters
    N_subbands = 256 # Number of frequency bins in the filter bank
    waveform_type  = "lfm"

    print("--- NPR Unit Test ---")
    print(f"Sampling Frequency: {f_sample/1e9:.1f} GHz | Subbands: {N_subbands}")
    print(f"Bandwidth Range: {min_bw/1e6:.1f} MHz to {max_bw/1e6:.1f} MHz")

    # 2. Instantiate Generators
    if waveform_type == "shifted_gaussian":
        waveform_generator = ShiftedGaussianNoiseWaveform(
            min_bandwidth=min_bw,
            max_bandwidth=max_bw,
            filter_length=filter_len,
            device=device
        )
    elif waveform_type == "lfm":
        waveform_generator = LFMWaveform(
            min_bandwidth=min_bw,
            max_bandwidth=max_bw,
            device=device
        )
    

    npr_analyzer = NPR(N=N_subbands, L=64, device=device)
    print("✅ Generators created successfully.")

    # 3. Generate a Batch of Waveforms
    generated_waveforms = waveform_generator.generate(
        num_samples=num_samples,
        batch_size=batch_size
    )
    print(f"✅ Generated waveforms with shape: {generated_waveforms.shape}")
    
    
    actual_bandwidths = waveform_generator.bandwidths
    actual_shifts = waveform_generator.shifts
    
    assert generated_waveforms.shape == (batch_size, num_samples), "Generated waveform shape is incorrect!"
    print("✅ Shape verification passed.")

    # 4. Visualize the Results using the NPR filter bank
    plot_npr_spectrograms(
        waveforms=generated_waveforms,
        f_sample=f_sample,
        npr=npr_analyzer,
        bandwidths=actual_bandwidths,
        shifts=actual_shifts,
        num_to_plot=4
    )