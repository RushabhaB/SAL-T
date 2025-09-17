"""
Created on Mon Aug 14 2023

@author: Kuan-Lin Chen

Modified from https://github.com/kjason/DnnNormTimeFreq4DoA/tree/main/SpeechEnhancement
"""
import argparse
from datetime import datetime
from data import WidebandDoADataset
from train import TrainParam,TrainRegressor
from utils import dir_path, check_device
from model import model_dict
import numpy as np
from loss import loss_dict
import hashlib
import os 
import torch.distributed as dist
import torch.multiprocessing as mp
import torch
import sys

import socket
from contextlib import closing

def find_free_port():
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(('', 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]

def init_process(rank, world_size, master_port):
    """Initializes the distributed process group."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(master_port)
    print(f"Starting inital process group. Current rank: {rank}, Master Port: {master_port}")
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    print(f"Finished init process group. Current rank: {rank}, Master Port: {master_port}")
def cleanup():
    """Destroys the distributed process group."""
    dist.destroy_process_group()

def main_worker(rank, world_size, args, trainset, validationset, master_port):
    use_ddp = args.ddp
    if use_ddp:
        init_process(rank, world_size, master_port)
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{rank}")
        else:
            raise ValueError("CUDA is not available.")
    else:
        device = torch.device(args.device)

    if rank == 0:
        print(f"Worker {rank} received train dataset with {len(trainset)} points.")
        print(f"Worker {rank} received validation dataset with {len(validationset)} points.")

    criterion = loss_dict[args.loss]

    for seed in args.seed_list:
        torch.manual_seed(seed)
        np.random.seed(seed)
        long_name = (f"{args.model}_t={args.train_data}_v={args.val_data}_n={args.N_sensors}_loss={args.loss}_mu={args.mu}_mo={args.momentum}_bs={args.batch_size}_epoch={args.mu_epoch[-1]}"
                     f"_wd={args.weight_decay}_seed={seed}_nsrc={'_'.join(map(str, args.n_sources_train))}_rg={str([int(s) for s in args.deg_range])}_sep={str([int(s) for s in args.min_sep])}"
                     f"_snr={str(args.snr_range)}_oc={args.onecycle}").replace(' ','').replace('.','').replace(',','').replace('[','').replace(']','')
        name_hash = hashlib.md5(long_name.encode()).hexdigest()
        
        if args.resume and not args.noresume:
            name = "MultiBandFixedDOAEstimator_N_sb_32_Lsb_3_LDoA_3_seed1026_b320e652d7da"
        else:
            name = f"{args.model}_seed{seed}_{name_hash[:12]}_fineTune" 
        
        if rank == 0:
            print(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} Starting training task {name}")

        array_setting = {'N_sensors': args.N_sensors,'T_snapshots_per_sub_band': args.T_snapshots_per_sub_band,'N_subbands': args.N_subbands,'L_taps': args.L_taps,
                          'd': args.d, 'f_center': args.f_center, 'model': args.model, 'full_descriptive_name': long_name}

        tp = TrainParam(mu=args.mu, mu_scale=args.mu_scale, mu_epoch=args.mu_epoch, weight_decay=args.weight_decay, momentum=args.momentum, batch_size=args.batch_size, val_batch_size=args.val_batch_size, nesterov=args.nesterov and not args.nonesterov, onecycle=bool(args.onecycle), optimizer=args.optimizer, grad_clip_norm=args.grad_clip_norm)
        
        net_func = model_dict[args.model]
        if args.fineTune:
            net = net_func(args.N_sensors, K_doas=9)
        else:
            net = net_func(args.N_sensors, K_doas=max(args.n_sources_train))

        TrainRegressor(name=name, 
                        net=net, 
                        tp=tp, 
                        trainset=trainset, 
                        validationset=validationset, 
                        criterion=criterion,
                        seed=seed, 
                        resume=args.resume and not args.noresume, 
                        checkpoint_folder=args.checkpoint_folder, 
                        num_workers=args.num_workers, milestone=args.milestone, 
                        print_every_n_batch=args.print_every_n_batch, fp16=bool(args.fp16), 
                        source_consistent_sampling=args.consistent_sampling, 
                        meta_data=array_setting, 
                        device=device, 
                        rank=rank, 
                        world_size=world_size if use_ddp else 1,
                        use_ddp=use_ddp).train()

        if rank == 0:
            print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} Training task {name} is completed\n")

    if use_ddp:
        cleanup()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a DNN model for wideband DoA estimation', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
     
    # --- MODIFIED: Add gpu_ids argument ---
    parser.add_argument('--gpu_ids', default=None, nargs='+', type=int, help='List of specific GPU IDs to use for training (e.g., 1 2 3)')
    
    # --- This block MUST come before any torch imports if you want to set CUDA_VISIBLE_DEVICES ---
    # Parse only the known arguments to check for gpu_ids
    args, _ = parser.parse_known_args()
    if args.gpu_ids:
        gpu_str = ",".join(map(str, args.gpu_ids))
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_str
        print(f"INFO: Setting CUDA_VISIBLE_DEVICES='{gpu_str}'")

    
    # ... (All your arguments remain the same) ...
    parser.add_argument('--ddp', action='store_true', help='Enable Distributed Data Parallel training')
    parser.add_argument('--only_RAM', action='store_true', help='Enable dataset generation in memoey only')
    parser.add_argument('--device', default='cuda:0', type=check_device, help='Device for single-process training: cuda:0, cuda:1, or cpu')
    parser_resume_group = parser.add_mutually_exclusive_group()
    parser_resume_group.add_argument('--resume', dest='resume', action='store_true', help='resume from the last checkpoint', default=True)
    parser_resume_group.add_argument('--no-resume', dest='noresume', action='store_true', help='start a new training or overwrite the last one', default=False)
    parser.add_argument('--checkpoint_folder', default='./checkpoint/', type=dir_path, help='path to the checkpoint folder')
    parser.add_argument('--optimizer', default='SGD', choices=['SGD', 'AdamW'], help='optimizer')
    parser.add_argument('--mu', default=0.5, type=float, help='learning rate')
    parser.add_argument('--momentum', default=0.5, type=float, help='momentum')
    parser_nesterov_group = parser.add_mutually_exclusive_group()
    parser_nesterov_group.add_argument('--nesterov', dest='nesterov', action='store_true', help='enable Nesterov momentum', default=True)
    parser_nesterov_group.add_argument('--no-nesterov', dest='nonesterov', action='store_true', help='disable Nesterov momentum', default=False)
    parser.add_argument('--batch_size', default=4096, type=int, help='training batch size')
    parser.add_argument('--val_batch_size', default=4096, type=int, help='validation batch size')
    parser.add_argument('--weight_decay', default=0.0, type=float, help='weight decay')
    parser.add_argument('--mu_scale', default=[1.0], nargs='+', type=float, help='learning rate scaling')
    parser.add_argument('--mu_epoch', default=[50], nargs='+', type=int, help='epochs to scale the learning rate')
    parser.add_argument('--milestone', default=[10, 20, 50, 80, 100], nargs='+', type=int, help='epochs to save model')
    parser.add_argument('--print_every_n_batch', default=500, type=int, help='print status every n batches')
    parser.add_argument('--seed_list', default=[0], nargs='+', type=int, help='random seeds')
    parser.add_argument('--model', default='MultiBandDOA_Shared_L_sb_3_L_DoA_4', choices=list(model_dict.keys()), help='the DNN model')
    parser.add_argument('--loss', default='AngleMSE', choices=list(loss_dict.keys()), help='loss function')
    parser.add_argument('--train_data', default=200, type=int, help='Number training datapoints per source count')
    parser.add_argument('--val_data', default=60, type=int, help='Number validation datapoints per source count')
    parser.add_argument('--num_workers', default=2, type=int, help='Number of workers for dataloader')
    parser.add_argument('--snr_range', default=[-10, 20], nargs='+', type=float, help='SNR range')
    parser.add_argument('--N_sensors', default=5, type=int, help='N-element ULA')
    parser.add_argument('--deg_range', default=[-60, 60], nargs='+', type=float, help='DoA range in degrees')
    parser.add_argument('--min_sep', default=[3, 3, 3, 3, 3, 3, 3, 3, 3], nargs='+', type=float, help='min separations in degrees')
    parser.add_argument('--T_snapshots_per_sub_band', default=10, type=int, help='snapshots per subband')
    parser.add_argument('--F_sample', default=1e9, type=float, help='Sampling rate')
    parser.add_argument('--N_subbands', default=32, type=int, help='Number of subbands')
    parser.add_argument('--L_taps', default=16, type=int, help='FIR filter taps')
    parser.add_argument('--n_sources_train', default=[1, 2, 3, 4, 5, 6, 7, 8, 9], nargs='+', type=int, help='num sources for training')
    parser.add_argument('--n_sources_val', default=[1, 2, 3, 4, 5, 6, 7, 8, 9], nargs='+', type=int, help='num sources for validation')
    parser.add_argument('--fp16', default=0, type=int, help='use mixed precision training')
    parser.add_argument('--onecycle', default=1, type=int, help='use OneCycleLR')
    parser.add_argument('--d', default=0.01, type=float, help='sensor spacing')
    parser.add_argument('--grad_clip_norm', default=0, type=float, help='gradient clipping norm')
    parser.add_argument('--f_center', default=5e9, type=float, help='Center frequency')
    parser.add_argument('--bandwidth', default=[100e6,400e6], nargs='+',type=float, help='Bandwidth range')
    parser.add_argument('--noise_power', default=1e-3, type=float, help='Noise power')
    parser.add_argument('--consistent_sampling', default=1, type=int, help='each batch has same number of sources')
    parser.add_argument('--generate_on_the_fly', default=0, type=int, help='Data is generated on the fly')
    parser.add_argument('--save_dataset', default=0, type=int, help='1 or 0. (1): save the datasets, (0): not saving')
    parser.add_argument('--time_series_only', default=0, type=int, help='1 or 0. (1): use only time series data, (0): subbanded data')

    args = parser.parse_args()

    if "NarrowBand_NN" in args.model:
        if not args.time_series_only:
            raise ValueError(" To use narrowband model you need to use time series data.")
    elif "MultiBand" in args.model:
        if args.time_series_only:
            raise ValueError(" To use multiband model you need to use subbanded time series data.")

    # --- MODIFIED: Main process creates and prepares the dataset ---
    if args.ddp:
        # Set the start method to 'fork' to allow passing complex objects
        # This is often the default on Linux but good to be explicit.
        # Note: 'fork' is not available on Windows. This solution is for Linux/macOS.
        try:
            mp.set_start_method('fork')
        except RuntimeError:
            print("Start method 'fork' is not available. This shared memory approach is for Linux/macOS.")
            sys.exit(1)

    # --- Create datasets ONCE in the main process ---
    print("Main process is creating the datasets...")

    waveform_configurations = [
        {
            'type': 'shifted_gaussian',
            'params': {'min_bandwidth': args.bandwidth[0], 'max_bandwidth': args.bandwidth[1], 'filter_length': 129}
        }
    ]
    
    trainset = WidebandDoADataset(mode = "train",
        N_datapoints_per_src=args.train_data, N_snapshot_per_subband=args.T_snapshots_per_sub_band,
        N_subbands=args.N_subbands, N_sensors=args.N_sensors, L_taps=args.L_taps, d=args.d,
        f_sample=args.F_sample, f_center=args.f_center, num_sources=args.n_sources_train,
        snr_dB_range=args.snr_range, seed=5000000, angle_rad_range=[i * np.pi/180 for i in args.deg_range],
        min_sep=[i * np.pi/180 for i in args.min_sep], pow_noise=args.noise_power, device='cpu',waveform_configs=waveform_configurations,save_dataset=args.save_dataset,
        time_series_only=args.time_series_only, generate_on_the_fly=args.generate_on_the_fly, only_RAM=args.only_RAM
    )
    validationset = WidebandDoADataset( mode ="val",
        N_datapoints_per_src=args.val_data, N_snapshot_per_subband=args.T_snapshots_per_sub_band,
        N_subbands=args.N_subbands, N_sensors=args.N_sensors, L_taps=args.L_taps, d=args.d,
        f_sample=args.F_sample, f_center=args.f_center, num_sources=args.n_sources_val,
        snr_dB_range=args.snr_range, seed=3000000, angle_rad_range=[i * np.pi/180 for i in args.deg_range],
        min_sep=[i * np.pi/180 for i in args.min_sep], pow_noise=args.noise_power, device='cpu',waveform_configs=waveform_configurations,
        save_dataset=args.save_dataset,
        time_series_only=args.time_series_only,
        generate_on_the_fly=args.generate_on_the_fly,
        only_RAM=args.only_RAM
    )
    
    # --- Move tensors to shared memory ---
    if args.ddp:
        trainset.share_memory()
        validationset.share_memory()
        print("Dataset tensors moved to shared memory.")
    
    if args.ddp:
        world_size = torch.cuda.device_count()
        master_port = find_free_port()
        print(f"Found {world_size} GPUs. Spawning DDP processes on port {master_port}...")
        # Pass the shared dataset objects to the workers
        mp.spawn(main_worker, args=(world_size, args, trainset, validationset,master_port), nprocs=world_size, join=True)
    else:
        print(f"Starting single-process training on device: {args.device}")
        main_worker(0, 1, args, trainset, validationset,None)

    print("Main script finished.")