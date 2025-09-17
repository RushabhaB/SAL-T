import math 
import scipy 
import scipy.constants
import torch 
from utils import NPR, get_separated_samples, dataset_exceeds_memory
import numpy as np 
from torch.utils.data import Dataset, DataLoader, Sampler
from typing import Iterator, List, Dict, Any, Optional
from tqdm import tqdm 
import torch.distributed as dist
import os
import h5py
from datetime import datetime
from Waveform import Waveform, waveform_factory
import matplotlib.pyplot as plt
import psutil

SPEED_OF_LIGHT = scipy.constants.c

class ArrayManifold():
    @torch.no_grad()
    def __init__(self, d: float, N_sensors: int, f_sample: float, device: str = 'cpu'):
        self.d=d
        self.N_sensors = N_sensors
        self.pos = torch.arange(N_sensors) * d # Assuming ULA for now
        self.pos = self.pos.unsqueeze(1) # Ensuring that it is N_sensors x 1 vecor 
        self.f_sample = f_sample
        self.device = device
        self.dtype = torch.complex64
    
    def getWidebandArrayManifold(self, theta: torch.Tensor, N_samples: int):
        '''
        Inputs
        theta [tensor.size = B x N_users]
        '''
        
        T = 1/ self.f_sample # Sampling Period
        tau = self.getDelays(theta) # B x N_sensors x N_users

        i = torch.linspace(-N_samples // 2, (-N_samples // 2)+N_samples, N_samples, dtype=theta.dtype, device=self.device)
        
        kaiser_window = torch.kaiser_window(
            window_length=N_samples,
            periodic=True,
            beta=16.32173921,
            device=self.device
        )
        
        i_reshaped = i.view(1,N_samples, 1, 1)
        tau_reshaped = tau.unsqueeze(1) / T
        frac_delay = tau_reshaped % 1
        int_delay = tau_reshaped // 1
        sinc_arg = (i_reshaped + frac_delay - 0.5)

       
        A_stack = torch.sinc(sinc_arg) * kaiser_window.view(1, N_samples, 1, 1)

        return A_stack.to(self.dtype), int_delay, tau
    
    def getDelays(self, theta: torch.Tensor):
        theta = theta.unsqueeze(1) 
        pos_reshaped = self.pos.unsqueeze(0) 
        tau =  pos_reshaped * torch.sin(theta) / SPEED_OF_LIGHT # [ B x N_sensors x N_src]
        return tau 
    
    def getNarrowbandArrayManifold(self,theta: torch.Tensor, N_samples: int):
        pass 
    

class WidebandDoADataset(Dataset):
    def __init__(self,
                mode : str,
                N_datapoints_per_src: int, 
                N_snapshot_per_subband: int, 
                N_subbands: int, 
                N_sensors: int,
                L_taps: int,
                d: float,
                f_sample: float,
                f_center: float,
                num_sources: List[int],
                snr_dB_range: List[float],
                seed: int,
                angle_rad_range: List[float],
                min_sep: List[float],
                pow_noise: float,
                waveform_configs: List[Dict[str, Any]],
                device: str = 'cpu',
                time_series_only: bool = False,
                generate_on_the_fly: bool = False,
                save_dataset = False,
                only_RAM = True
                ):
        
        self.only_RAM = only_RAM
        
        self.save_dataset = save_dataset
        self.num_sources = num_sources
        self.d = d
        self.L_taps = L_taps

        # The NPR filter bank requires an even number of subbands (channels).
        if N_subbands % 2 != 0:
            raise ValueError("N_subbands (number of subbands) must be an even number.")

        self.N_subbands = N_subbands
        self.N_sensors = N_sensors
        self.f_sample = f_sample
        self.N_datapoints_per_src = N_datapoints_per_src
        self.N_snapshot_per_subband = N_snapshot_per_subband // 2 + L_taps // 4
        self.N_snapshots = self.N_snapshot_per_subband * self.N_subbands
        self.snr_dB_range = snr_dB_range
        self.seed = seed
        self.angle_rad_range = angle_rad_range
        self.min_sep = min_sep
        self.f_center = f_center
        self.N_datapoints = N_datapoints_per_src * len(num_sources)
        self.arrayManifold = ArrayManifold(d, self.N_sensors, self.f_sample)
        self.npr = NPR(N=self.N_subbands, L=L_taps, device='cpu')

        samples = int(np.ceil(2*self.N_sensors*(self.d * self.f_sample)/ SPEED_OF_LIGHT))
        # Ensuring that all the samples capture the maximum delay
        self.array_samples = min(500 ,max(2 * samples, 256))

        self.pow_noise = pow_noise
        self.device = device
        self.time_series = time_series_only
        self.generate_on_the_fly = generate_on_the_fly
        self.waveform_configs = waveform_configs
        self.h5_file = None
        
        Waveform.set_system_f_sample(f_sample)
        if self.only_RAM:
            print("✅ 'only_RAM' is True. Generating dataset directly into memory.")
            self._generate_data_in_ram()
            self.load_RAM = True # Set flag to ensure __getitem__ reads from RAM tensors
        elif self.generate_on_the_fly:
            print("Dataset initialized for ON-THE-FLY generation.")
            self.n_src_labels = torch.zeros(self.N_datapoints, dtype=torch.long)
            for k, n_src in enumerate(self.num_sources):
                start_idx = k * self.N_datapoints_per_src
                end_idx = (k + 1) * self.N_datapoints_per_src
                self.n_src_labels[start_idx:end_idx] = n_src
            print("Source number labels created for sampler.")
        else:
            self.dataset_folder = f'./datasets_{mode}/'
            os.makedirs(self.dataset_folder, exist_ok=True)

            self.path = os.path.join(self.dataset_folder,(f"{mode}_d={d}_fc_GHz={f_center/1e9}_fs_GHz={f_sample/1e9}_N={N_sensors}_T={N_snapshot_per_subband}_nsrc={str(num_sources)}"
                    f"_seed={seed}_rg={str(str([int(np.ceil(s * 180/np.pi)) for s in angle_rad_range]))}_sep={str([int(np.ceil(s * 180/np.pi)) for s in min_sep])}"
                    f".hdf5").replace(' ','').replace(',','_').replace('[','').replace(']',''))
            
            if os.path.exists(self.path):
                print((f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [data.py] A dataset already exists at {self.path}"
                    " (remove the existing dataset if you want to create a new one)"))
                self._load_dataset()         
            else:
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [data.py] Dataset not found. Generating a new one at {self.path}")
                self.generate_data()
    
    def share_memory(self):
        self.Y_dataset.share_memory_()
        self.angle_labels.share_memory_()
    
    def _load_dataset(self):
        """Helper function to decide and load data based on the only_RAM flag and file size."""
        with h5py.File(self.path, 'r') as hf:
            if self.N_datapoints > hf["source_number"].shape[0]:
                self.N_datapoints = hf["source_number"].shape[0]
                print(f"Given number of datapoints exceeds dataset size. Changing it to {self.N_datapoints}")
            
            fits_in_memory =not  dataset_exceeds_memory(self.path, 'Snapshots', self.N_datapoints)
            
            if fits_in_memory:
                print("Dataset is small enough to fit. Loading into RAM.")
                self.load_RAM = True
            else:
                print("Dataset is too large. Streaming from disk.")
                self.load_RAM = False

            self.n_src_labels = torch.from_numpy(hf["source_number"][0:self.N_datapoints])
            if self.load_RAM:
                print("Loading Snapshots and Angles into RAM...")
                self.Y_dataset = torch.from_numpy(hf["Snapshots"][0:self.N_datapoints])
                self.angle_labels = torch.from_numpy(hf["Angles"][0:self.N_datapoints])
                print("Successfully loaded entire dataset into RAM.")
            else:
                self.Y_dataset = None
                self.angle_labels = None
                print("Configured for on-disk streaming.")

    def _generate_data_in_ram(self):
        """Generates the entire dataset and stores it directly in torch tensors in RAM."""
        print("Pre-allocating memory for the full dataset...")
        snapshot_shape = (self.N_datapoints, self.N_sensors, self.N_snapshots)
        angles_shape = (self.N_datapoints, max(self.num_sources))
        
        self.Y_dataset = torch.empty(snapshot_shape, dtype=torch.complex64, device=self.device)
        self.angle_labels = torch.empty(angles_shape, dtype=torch.float32, device=self.device)
        self.n_src_labels = torch.empty((self.N_datapoints,), dtype=torch.long, device=self.device)

        batch_size = 512
        total_batches = sum(math.ceil(self.N_datapoints_per_src / batch_size) for _ in self.num_sources)

        with tqdm(total=total_batches, desc="Generating Dataset into RAM") as pbar:
            for k, n_src in enumerate(self.num_sources):
                pbar.set_postfix({"sources": n_src})
                N_batches = math.ceil(self.N_datapoints_per_src / batch_size)
                for b in range(N_batches):
                    batch_start_local = b * batch_size
                    batch_end_local = min((b + 1) * batch_size, self.N_datapoints_per_src)
                    current_batch_size = batch_end_local - batch_start_local

                    if current_batch_size == 0: continue

                    angles_rad = get_separated_samples(
                        range=self.angle_rad_range, min_sep=self.min_sep[k],
                        B=current_batch_size, K=n_src, seed=self.seed + k * N_batches + b,
                        device=self.device
                    )
                    
                    Y_batch = self.getSnapshots(self.arrayManifold, angles_rad, self.snr_dB_range, self.N_snapshots)
                    sorted_angles = torch.sort(angles_rad, dim=-1)[0]

                    
                    global_start_idx = k * self.N_datapoints_per_src + batch_start_local
                    global_end_idx = k * self.N_datapoints_per_src + batch_end_local
                    
        
                    self.Y_dataset[global_start_idx:global_end_idx] = Y_batch
                    self.angle_labels[global_start_idx:global_end_idx, :n_src] = sorted_angles
                    self.n_src_labels[global_start_idx:global_end_idx] = n_src
                    
                    pbar.update(1)
        
        print(f"Main process finished generating data directly into RAM.")

    def generate_data(self):
        """"
        This method contains the data generation loop.
        It should only be called by the main process (rank 0).
        """

        is_main_process = not dist.is_initialized() or dist.get_rank() == 0
        if not is_main_process:
            return

        print("Main process is generating the dataset in shared memory...")
        batch_size = 4096
        total_batches = sum(math.ceil(self.N_datapoints_per_src / batch_size) for _ in self.num_sources)
        self.n_src_labels = torch.zeros(self.N_datapoints, dtype=torch.long)
        with h5py.File(self.path, 'w') as hf:
            
            snapshot_shape = (self.N_datapoints, self.N_sensors, self.N_snapshots)
            angles_shape = (self.N_datapoints, max(self.num_sources))
            
            snapshot_chunks = (64, self.N_sensors, self.N_snapshots) 
            angles_chunks = (8192, max(self.num_sources)) 

            snapshots_dset = hf.create_dataset("Snapshots", snapshot_shape, dtype=np.complex64, chunks=snapshot_chunks, compression='lzf')
            angles_dset = hf.create_dataset("Angles", angles_shape, dtype=np.float32, chunks=angles_chunks, compression='lzf')
            n_src_dset = hf.create_dataset("source_number", (self.N_datapoints,), dtype=np.int64, chunks=(8192,))

            with tqdm(total=total_batches, desc="Generating Dataset") as pbar:
                for k, n_src in enumerate(self.num_sources):
                    pbar.set_postfix({"sources": n_src})
                    N_batches = math.ceil(self.N_datapoints_per_src / batch_size)
                    for b in range(N_batches):
                        batch_start_local = b * batch_size
                        batch_end_local = min((b + 1) * batch_size, self.N_datapoints_per_src)
                        current_batch_size = batch_end_local - batch_start_local

                        if current_batch_size == 0:
                            continue

                        angles_rad = get_separated_samples(
                            range=self.angle_rad_range, min_sep=self.min_sep[k],
                            B=current_batch_size, K=n_src, seed = self.seed + k * N_batches + b,
                            device=self.device
                        )

                        global_start_idx = k * self.N_datapoints_per_src + batch_start_local
                        global_end_idx = k * self.N_datapoints_per_src + batch_end_local

                        sorted_angles = torch.sort(angles_rad, dim=-1)[0]
                        Y_batch = self.getSnapshots(
                            self.arrayManifold, angles_rad, self.snr_dB_range, self.N_snapshots
                        )

                        angles_dset[global_start_idx:global_end_idx, :n_src] = sorted_angles.cpu().numpy()
                        n_src_dset[global_start_idx:global_end_idx] = n_src
                        self.n_src_labels[global_start_idx:global_end_idx] = n_src
                        snapshots_dset[global_start_idx:global_end_idx] = Y_batch.cpu().numpy()

                        pbar.update(1)

        self._load_dataset()
        file_size_gb = os.path.getsize(self.path) / (1024**3)
        print(f"Main process finished generating data. Final dataset size: {file_size_gb:.3f} GB")


    def getSnapshots(self,arrayManifold,angles_rad,snr_dB_range,N_snapshots):

        batch_size = angles_rad.shape[0]
        n_src = angles_rad.shape[1]

        array_manifold_time, int_delays, delays = arrayManifold.getWidebandArrayManifold(angles_rad,self.array_samples)
        array_manifold_time = array_manifold_time.permute(2,0,3,1) # Convert from [B x samples x N_sensors x n_src] to [N_sensors x B x n_src x samples]
        array_manifold_time_reshaped = array_manifold_time.reshape(self.N_sensors,batch_size*n_src,-1)
        
        data_samples = N_snapshots 
        total_waveforms = batch_size * n_src
        waveforms_per_type = [total_waveforms // len(self.waveform_configs)] * len(self.waveform_configs)
        for i in range(total_waveforms % len(self.waveform_configs)):
            waveforms_per_type[i] += 1

        all_waveforms = []
        for i, config in enumerate(self.waveform_configs):
            num_to_generate = waveforms_per_type[i]
            if num_to_generate > 0:
                waveform_obj = waveform_factory(config, device=self.device)
                waveforms_batch = waveform_obj.generate(num_samples=data_samples, batch_size=num_to_generate)
                all_waveforms.append(waveforms_batch)
        
        X_flat = torch.cat(all_waveforms, dim=0)
        shuffled_indices = torch.randperm(total_waveforms, device=self.device)
        X_flat_shuffled = X_flat[shuffled_indices]

        del X_flat

        X = X_flat_shuffled.reshape(batch_size, n_src, data_samples)
        X_reshaped = X.reshape(batch_size*n_src,data_samples) 


        permuted_manifold = array_manifold_time_reshaped.permute(1, 0, 2)
        conv_weights = permuted_manifold.reshape(
            batch_size * n_src * self.N_sensors, 1, self.array_samples
        )
        
        temp = torch.nn.functional.conv1d(input = X_reshaped.unsqueeze(0),
                                              weight = torch.flip(conv_weights,dims=[-1]),
                                              padding = permuted_manifold.shape[-1]-1,groups = n_src * batch_size)
        del conv_weights

        offset  = self.array_samples // 2 + int_delays.permute(0,3,2,1)
        indices = offset + torch.arange(data_samples)

        Y_time = temp.view(batch_size * n_src,self.N_sensors, -1).permute(1,0,2)

        del temp
         
        noise = torch.randn(size=(batch_size,self.N_sensors,self.N_snapshots),dtype=torch.complex64) * np.sqrt(self.pow_noise)
        snr_val = torch.rand(size=(batch_size,1,1),device=self.device) * (snr_dB_range[1]-snr_dB_range[0]) + snr_dB_range[0]
        amplitude_scale = 10**(snr_val/20) * np.sqrt(self.pow_noise)

        phase_shift = torch.exp(1j * 2 * np.pi * self.f_center * delays.permute(0,2,1)).unsqueeze(-1) # B x n_src x N_sensors x 1

        Y = Y_time.reshape(self.N_sensors,batch_size,n_src,-1)
        Y = Y.permute(1,2,0,3)
        Y = torch.gather(Y,dim=-1, index = indices.to(torch.int64))

        # Adding the phase induced by the carrier at baseband
        Y = Y * phase_shift
        Y = torch.sum(Y,dim=1,keepdim=False)

        # Scaling the output to have correct amplitude
        Y = Y / torch.linalg.norm(Y,dim=-1,keepdim=True) * np.sqrt(Y.shape[-1])
        Y = Y * amplitude_scale
       
        # Adding noise
        Y = Y + noise
        
        return Y

    def __len__(self):
        return self.N_datapoints
    
    def __getitem__(self, idx):
        n_src = self.n_src_labels[idx].item()
        if self.generate_on_the_fly:    
            k = self.num_sources.index(n_src)
            labels = torch.zeros(max(self.num_sources))
            angles_rad = get_separated_samples(
                            range=self.angle_rad_range, min_sep=self.min_sep[k],
                            B=1, K=n_src, seed = self.seed + idx,
                            device=self.device
                        )
            Y_time = self.getSnapshots(self.arrayManifold, angles_rad, self.snr_dB_range, self.N_snapshots).squeeze(0)
            labels[:n_src] = torch.sort(angles_rad,dim=-1)[0].squeeze(0)
        else:
            if self.load_RAM:
                Y_time = self.Y_dataset[idx]
                labels = self.angle_labels[idx]
            else:
                if self.h5_file is None:
                    self.h5_file =  h5py.File(self.path, 'r')

                Y_time = torch.from_numpy(self.h5_file["Snapshots"][idx])
                labels = torch.from_numpy(self.h5_file["Angles"][idx])

        if self.time_series:
            Y = Y_time
        else:
            Y = self.npr.analyze(Y_time.unsqueeze(0)).squeeze(0)
            Y = Y [... , self.L_taps//2 : ] # Removing the initial zeros in the data
            Y = torch.fft.fftshift(Y,dim=-2)

        return Y, labels, n_src
    
class SourceCountBatchSampler(Sampler[List[int]]):
    """
    A DDP-compliant batch sampler that prevents data loss by padding the dataset.
    """
    def __init__(self, n_src_labels: torch.Tensor, batch_size: int, drop_last: bool,
                 shuffle: bool = True, world_size: Optional[int] = None, rank: Optional[int] = None):

        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.epoch = 0

       
        grouped_indices = {}
        for idx, n_src_val in enumerate(n_src_labels):
            n_src = n_src_val.item()
            if n_src not in grouped_indices:
                grouped_indices[n_src] = []
            grouped_indices[n_src].append(idx)
        
        
        self.all_batches = []
        for n_src in grouped_indices:
            indices = grouped_indices[n_src]
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i : i + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                self.all_batches.append(batch)
        
        
        self.dist_sampler = None
        if world_size is not None and rank is not None:
            
            num_batches = len(self.all_batches)
            num_missing = (world_size - num_batches % world_size) % world_size
            if num_missing > 0:
                
                self.all_batches += self.all_batches[:num_missing]
            
            self.dist_sampler = torch.utils.data.DistributedSampler(
                self.all_batches, num_replicas=world_size, rank=rank, 
                shuffle=self.shuffle, drop_last=False 
            )
        


    def __iter__(self) -> Iterator[List[int]]:
        if self.dist_sampler:
            self.dist_sampler.set_epoch(self.epoch)
            for batch_idx in self.dist_sampler:
                yield self.all_batches[batch_idx]
        else:
            if self.shuffle:
                np.random.shuffle(self.all_batches)
            yield from self.all_batches

    def __len__(self) -> int:
        if self.dist_sampler:
            return len(self.dist_sampler)
        else:
            return len(self.all_batches)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

def plot_spectrograms(Y_freq_batch: torch.Tensor, n_src_batch: torch.Tensor, f_sample: float, num_to_plot: int = 4):
    """
    Visualizes the frequency-time spectrogram for a batch of data.

    Args:
        Y_freq_batch (torch.Tensor): The batch of frequency-domain data.
                                     Shape: (batch, sensors, freq_bins, time_snapshots)
        n_src_batch (torch.Tensor): Tensor containing the number of sources for each example.
        f_sample (float): The system sampling frequency in Hz.
        num_to_plot (int): The number of examples from the batch to plot.
    """
    num_to_plot = min(num_to_plot, Y_freq_batch.shape[0])
    if num_to_plot == 0:
        print("Nothing to plot.")
        return

    # Create subplots
    fig, axes = plt.subplots(num_to_plot, 1, figsize=(12, 5 * num_to_plot), squeeze=False)
    
    for i in range(num_to_plot):
        ax = axes[i, 0]
        
        # Select data for the first sensor of the i-th example
        # Shape: (freq_bins, time_snapshots)
        spectrogram_data = Y_freq_batch[i, 0, :, :]
        
        # Convert complex values to power and then to dB
        # Add a small epsilon to avoid log(0)
        power_data = torch.abs(spectrogram_data)**2
        db_data = 10 * torch.log10(power_data + 1e-12)
        
        # Move data to CPU for plotting
        db_data_np = db_data.cpu().numpy()
        
        # Define the axes for the plot
        num_snapshots = db_data_np.shape[1]
        
        # imshow plots the data, extent maps the pixel coordinates to data coordinates
        im = ax.imshow(
            db_data_np,
            aspect='auto',
            origin='lower',
            extent=[-0.5, num_snapshots - 0.5, -f_sample / 2e6, f_sample / 2e6] # Time (index), Freq (MHz)
        )
        
        # Add a color bar
        fig.colorbar(im, ax=ax, label='Power (dB)')
        
        # Set titles and labels
        n_src = n_src_batch[i].item()
        ax.set_title(f"Spectrogram of Example {i+1} (Sensor 0) | Sources: {n_src}")
        ax.set_xlabel("Time Snapshot Index")
        ax.set_ylabel("Frequency (MHz)")

    fig.tight_layout()
    plt.show()

if __name__ == "__main__":

    print("🚀 Starting WidebandDoADataset Test...")

    waveform_configurations = [
        {
            'type': 'shifted_gaussian',
            'params': {'min_bandwidth': 400e6, 'max_bandwidth': 600e6, 'filter_length': 129}
        }
    ]

    # 1. Define Dataset Parameters
    params = {
        'mode': 'train',
        'N_datapoints_per_src': 10,
        'N_snapshot_per_subband': 128, 
        'N_subbands': 256,             # Must be even
        'N_sensors': 4,
        'L_taps': 64,                # For the NPR filter
        'd': 0.5,                    # Assuming half-wavelength spacing for a center frequency
        'num_sources': [3, 4],       # Generate data for 1-source and 2-source cases
        'snr_dB_range': [20, 20],
        'seed': 1000,
        'angle_rad_range': [-np.pi/3, np.pi/3],
        'min_sep': [np.pi/10, np.pi/10],             # Minimum 10 degrees of separation between sources
        'd': 0.01,                    # Assuming half-wavelength spacing for a center frequency
        'f_sample': 2e9,             # Sampling frequency (e.g., 3 GHz)
        'angle_rad_range': [-np.pi/6, np.pi/6],
        'min_sep': [np.pi/1000, np.pi/1000],             # Minimum 10 degrees of separation between sources
        'pow_noise': 1e-3,           # Power of the noise term
        'f_center': 6e9,             # Center frequency
        'waveform_configs': waveform_configurations,
        'time_series_only': 0,
        'save_dataset': 0,
        'generate_on_the_fly': 1,
        'device': 'cpu'
    }
    
    print(f"Using device: {params['device']}")

    if len(params['min_sep']) != len(params['num_sources']):
        raise ValueError(f"len(min_sep)={len(params['min_sep'])} does not match len(num_sources_list)={len(params['num_sources'])}")


    # 2. Instantiate the Dataset
    try:
        wideband_dataset = WidebandDoADataset(**params)
        if not params['generate_on_the_fly']:
            wideband_dataset.generate_data()
        print(f" Dataset created successfully with {len(wideband_dataset)} total data points.")
    except Exception as e:
        print(f" Error creating dataset: {e}")
        exit()

    

    # 3. Create a DataLoader
    batch_size = 4
    sampler = SourceCountBatchSampler(
        n_src_labels=wideband_dataset.n_src_labels,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )


    data_loader = DataLoader(
        dataset=wideband_dataset,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=True
    )

    # 4. Fetch and Inspect a Batch
    print(f"\nFetching one batch of size {batch_size}...")
    try:
        Y_freq_batch, labels_batch, n_src_batch = next(iter(data_loader))
        print("✅ Batch fetched successfully.")
    except Exception as e:
        print(f"❌ Error fetching batch from DataLoader: {e}")
        exit()
        
    # 5. Verify Shapes and Types (Unit Test)
    print("\n--- Verifying Batch Properties ---")
    
    # Expected shapes
    max_sources = max(params['num_sources'])
    expected_y_shape = (batch_size, params['N_sensors'], params['N_subbands'], params['N_snapshot_per_subband'])
    expected_labels_shape = (batch_size, max_sources)
    
    print(f"Y (Frequency Snapshots) Tensor:")
    print(f"  - Shape: {Y_freq_batch.shape}")
    print(f"  - DType: {Y_freq_batch.dtype}")
    print(f"  - Device: {Y_freq_batch.device}")
    
    print(f"Labels (Angles) Tensor:")
    print(f"  - Shape: {labels_batch.shape}")
    print(f"  - DType: {labels_batch.dtype}")
    print(f"  - Device: {labels_batch.device}")

    # Assertions to formalize the test
    assert Y_freq_batch.shape == expected_y_shape, "Y batch shape is incorrect!"
    assert labels_batch.shape == expected_labels_shape, "Labels batch shape is incorrect!"
    assert Y_freq_batch.dtype == torch.complex64, "Y batch dtype should be complex64!"
    assert labels_batch.dtype == torch.float32, "Labels batch dtype should be float32!"
    
    print("\n✅ All checks passed! The dataset generation pipeline is working as expected.")
    
    # Optional: Print a sample from the batch
    print("\n--- Sample Data ---")
    print("First label set (angles in rad):")
    print(labels_batch[:,:n_src_batch[0]])
    print("-" * 20)

    print("\n--- Visualizing Batch Spectrograms ---")
    plot_spectrograms(
        Y_freq_batch=Y_freq_batch,
        n_src_batch=n_src_batch,
        f_sample=params['f_sample'],
        num_to_plot=min(4, batch_size) # Plot up to 4 examples from the batch
    )







       
