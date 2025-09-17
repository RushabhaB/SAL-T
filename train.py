"""
Created on Mon Aug 14 2023

@author: Kuan-Lin Chen and Rushabha Balaji

Modified from https://github.com/kjason/SubspaceRepresentationLearning/

"""

import sys
import os
import time
import torch
import scipy.io
import math
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from data import SourceCountBatchSampler
from tqdm import tqdm
import torch.distributed as dist
from utils import get_device_name, device_to_string
from loss import AngleMSE


torch.autograd.set_detect_anomaly(True)

class TrainParam:
    def __init__(self,
                mu,
                mu_scale,
                mu_epoch,
                weight_decay,
                momentum,
                batch_size,
                val_batch_size,
                nesterov,
                onecycle,
                optimizer,
                grad_clip_norm
                ):
        assert len(mu_scale)==len(mu_epoch), "the length of mu_scale and mu_epoch should be the same"        
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.max_epoch = mu_epoch[-1]
        self.mu = mu
        self.mu_scale = mu_scale
        self.mu_epoch = mu_epoch
        self.nesterov = nesterov
        self.onecycle = onecycle
        self.optimizer = optimizer
        self.grad_clip_norm = grad_clip_norm

class TrainRegressor:
    pin_memory = True
    ckpt_filename = 'train.pt'
    def __init__(self,
                name,
                net,
                tp,
                trainset,
                validationset,
                criterion,
                seed,
                device,
                resume,
                checkpoint_folder,
                num_workers,
                rank,
                world_size,
                milestone = [],
                print_every_n_batch = 1,
                fp16 = False,
                source_consistent_sampling= True,
                use_ddp = False,
                meta_data = None,
                ):
        
        self.rank = rank
        self.world_size = world_size
        self.device = device
        torch.manual_seed(seed + self.rank)
        self.criterion = criterion
        self.net = net.to(self.device)
        self.use_ddp = use_ddp
    
        if self.use_ddp:
            self.net = torch.nn.parallel.DistributedDataParallel(self.net, device_ids=[self.rank])

        self.checkpoint_folder = checkpoint_folder
        self.name = name
        self.seed = seed
        self.num_workers = num_workers
        self.milestone = milestone
        self.print_every_n_batch = print_every_n_batch
        self.trainset = trainset
        self.validationset = validationset
        self.pin_memory = 'cuda' in device_to_string(self.device)
        self.fp16 = fp16 and self.pin_memory
        self.get_same_src_in_batch = source_consistent_sampling
            
        
        if self.rank == 0:
            print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] {get_device_name(self.device)}")
            self.num_parameters = self.count_parameters()
            print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] number of parameters in the model {name}: {self.num_parameters:,}")

        if self.get_same_src_in_batch:
            ddp_params = {'world_size': self.world_size, 'rank': self.rank} if self.use_ddp else {}

            train_batch_sampler = SourceCountBatchSampler(trainset.n_src_labels, tp.batch_size, drop_last=True, shuffle=True, **ddp_params)
            val_batch_sampler = SourceCountBatchSampler(validationset.n_src_labels, tp.val_batch_size, drop_last=True, shuffle=False, **ddp_params)
            
            self.trainloader = torch.utils.data.DataLoader(trainset, batch_sampler=train_batch_sampler, num_workers=self.num_workers, pin_memory=self.pin_memory)
            self.validationloader = torch.utils.data.DataLoader(validationset, batch_sampler=val_batch_sampler, num_workers=self.num_workers, pin_memory=self.pin_memory)
        else:
            train_dist_sampler = torch.utils.data.DistributedSampler(trainset, num_replicas=self.world_size, rank=self.rank) if self.use_ddp else None
            val_dist_sampler = torch.utils.data.DistributedSampler(validationset, num_replicas=self.world_size, rank=self.rank) if self.use_ddp else None

            shuffle = False if self.use_ddp else True

            self.trainloader = torch.utils.data.DataLoader(trainset,batch_size=tp.batch_size,shuffle=shuffle,num_workers=self.num_workers,
                                                           pin_memory=self.pin_memory,drop_last=False,sampler=train_dist_sampler)
            self.validationloader = torch.utils.data.DataLoader(validationset,batch_size=tp.val_batch_size,shuffle=False,num_workers=self.num_workers
                                                                ,pin_memory=self.pin_memory,drop_last=False,sampler=val_dist_sampler)

        if tp.optimizer == "SGD":
            self.optimizer = torch.optim.SGD(self.net.parameters(),lr=tp.mu,momentum=tp.momentum,nesterov=tp.nesterov,weight_decay=tp.weight_decay)
        elif tp.optimizer == "AdamW":
            self.optimizer = torch.optim.AdamW(self.net.parameters(),lr=tp.mu,weight_decay=tp.weight_decay)
        else:
            raise ValueError(f"optimizer {self.tp.optimizer} not implemented")
        
        if tp.onecycle is True:
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizer,max_lr=tp.mu,steps_per_epoch=len(self.trainloader),epochs=tp.max_epoch)
        else:
            self.mu_lambda = lambda i: next(tp.mu_scale[j] for j in range(len(tp.mu_epoch)) if min(tp.mu_epoch[j]//(i+1),1.0) >= 1.0) if i<tp.max_epoch else 0
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer,lr_lambda=self.mu_lambda)
        
        self.scaler = torch.amp.GradScaler(enabled=self.fp16)
        self.tp = tp
        self.total_train_time = 0
        self.start_epoch = 1
        self.train_loss = []
        self.validation_loss = []
        self.val_mse = []
        self.best_validation_loss = sys.float_info.max
        self.ckpt_path = os.path.join(self.checkpoint_folder,self.name,self.ckpt_filename)

        if resume is True and os.path.isfile(self.ckpt_path):
            if self.rank == 0:
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] resuming {self.name} from a checkpoint at {self.ckpt_path}",flush=True)
            self.__load()

        else:
            init_validation_loss, init_val_mse = self.validation()
            if self.rank == 0:
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] ready to train {self.name} from scratch...",flush=True)
                self.init_validation_loss = init_validation_loss
                self.best_validation_loss = init_validation_loss
                self.__save_net('init_model.pt')
                self.__save(0)
                self.__save_meta_data(meta_data)
 
    def __get_lr(self):
            for param_group in self.optimizer.param_groups:
                return param_group['lr']

    def __check_folder(self):
        if self.rank == 0:
            path = os.path.join(self.checkpoint_folder, self.name)
            os.makedirs(path, exist_ok=True)

    def __load(self):
        # Load checkpoint.
        map_location = f'cuda:{self.rank}' if self.use_ddp else self.device
        checkpoint = torch.load(self.ckpt_path, map_location=map_location)
        model_to_load = self.net.module if self.use_ddp else self.net
        
        model_state_dict = checkpoint['net']
        if any(k.startswith('module.') for k in model_state_dict.keys()):
            model_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}

        model_to_load.load_state_dict(model_state_dict)

        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.scaler.load_state_dict(checkpoint['scaler'])
        self.best_validation_loss = checkpoint['best_validation_loss']
        self.start_epoch = checkpoint['epoch'] + 1
        self.train_loss = checkpoint['train_loss']
        self.validation_loss = checkpoint['validation_loss']
        self.total_train_time = checkpoint['total_train_time']
        self.init_validation_loss = checkpoint['init_validation_loss']
    
    def __load_fineTune(self):
        # Load checkpoint.
        map_location = f'cuda:{self.rank}' if self.use_ddp else self.device
        checkpoint = torch.load(self.fine_tune_model_name, map_location=map_location)
        model_to_load = self.net.module if self.use_ddp else self.net
        
        model_state_dict = checkpoint
        if any(k.startswith('module.') for k in model_state_dict.keys()):
            model_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}

        model_to_load.load_state_dict(model_state_dict)


        

    def __save_meta_data(self,meta_data):
        if self.rank == 0 and meta_data is not None:
            self.__check_folder()
            torch.save(meta_data, os.path.join(self.checkpoint_folder,self.name,'meta_data.pt'))

    def __save_net(self,filename):
        if self.rank == 0:
            self.__check_folder()
            net_path = os.path.join(self.checkpoint_folder,self.name,filename)
            model_to_save = self.net.module if self.use_ddp else self.net
            torch.save(model_to_save.state_dict(), net_path)
            print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [TrainRegressor] Model saved at {net_path}")

    def __save(self,epoch):
        if self.rank == 0:
            model_to_save = self.net.module if self.use_ddp else self.net
            state = {
                'net': model_to_save.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(),
                'scaler': self.scaler.state_dict(),
                'init_validation_loss': self.init_validation_loss,
                'best_validation_loss': self.best_validation_loss,
                'epoch': epoch,
                'train_loss': self.train_loss,
                'validation_loss': self.validation_loss,
                'num_param': self.num_parameters,
                'seed': self.seed,
                'mu': self.tp.mu,
                'mu_scale': self.tp.mu_scale,
                'mu_epoch': self.tp.mu_epoch,
                'weight_decay': self.tp.weight_decay,
                'momentum': self.tp.momentum,
                'batch_size': self.tp.batch_size,
                'total_train_time': self.total_train_time,
                }
            self.__check_folder()
            torch.save(state, self.ckpt_path)
            print('{} [train_regressor.py] checkpoint saved at {}'.format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"),self.ckpt_path))
            del state['net'], state['optimizer'], state['scheduler'], state['scaler']
            state_path = os.path.join(self.checkpoint_folder,self.name,'train.mat')
            scipy.io.savemat(state_path,state)
            print('{} [train_regressor.py] state saved at {}'.format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"),state_path))
    
    def count_parameters(self):
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)
    

    def train(self):
        for i in range(self.start_epoch,self.tp.max_epoch+1):
            
            if self.get_same_src_in_batch:
                self.trainloader.batch_sampler.set_epoch(i)
                self.validationloader.batch_sampler.set_epoch(i)

            lr = self.__get_lr()
            num_batch = len(self.trainloader)
            tic = time.time()
            train_loss = self.__train(i)
            toc = time.time()
        
            if self.use_ddp:
                dist.barrier(device_ids=[self.rank])
                
            validation_loss, val_mse = self.validation()

            if self.rank ==0:
                self.total_train_time += (toc-tic)

                print('{} [train_regressor.py] [Validation] epoch: {:4d}/{} batch: {:6d}/{} lr: {:.1e} loss: {:11.4e} loss_mse {:11.4e} best loss: {:11.4e} | training speed: {:.2f} seconds/epoch'.format(
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    i,
                    self.tp.max_epoch,
                    num_batch,
                    num_batch,
                    lr,
                    validation_loss,
                    val_mse,
                    min(self.best_validation_loss,validation_loss),
                    self.total_train_time/i
                    ),flush=True)
    
                self.train_loss.append(train_loss)
                self.validation_loss.append(validation_loss)
                
                if validation_loss < self.best_validation_loss:
                    self.best_validation_loss = validation_loss
                    self.__save_net('best_model.pt')

                for k in self.milestone:
                    if k==i:
                        self.__save_net('epoch_'+str(k)+'_model.pt')
                        self.__save(k)
                        self.save_loss_plots()

                if math.isnan(train_loss):
                    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] NaN train loss... break the training loop".format())
                    break

        if self.rank == 0 and self.start_epoch<self.tp.max_epoch+1:
            self.__save_net('last_model.pt')
            self.__save(i)
            print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] end of training at epoch {i} for the model saved at {self.ckpt_path}")
            self.save_loss_plots()
        elif self.rank == 0:
            print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] the model {self.ckpt_path} has already been trained for {self.tp.max_epoch} epochs")
        return self
    
    def save_loss_plots(self):
        plt.figure()
        plt.plot((np.asarray(self.train_loss)),label='train')
        plt.plot((np.asarray(self.validation_loss)),label='validation')
        plt.grid()
        plt.xlabel('Epoch')
        plt.ylabel('Angle MSE (rad)')
        plt.legend()
        plt.savefig(os.path.join(self.checkpoint_folder,self.name,'training_loss.png'))
        plt.close()
        return None
    
    def __train(self,epoch_idx):
        tic = time.time()
        self.net.train()
        accumulated_train_loss = 0
        total = 0
        torch.manual_seed(self.seed+epoch_idx)
        lr = self.__get_lr()
        num_batch = len(self.trainloader)
        for batch_idx, (inputs, targets, src_number) in enumerate(self.trainloader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            with torch.autocast(enabled=self.fp16, device_type='cuda', dtype=torch.float16):
                outputs = self.net(inputs)
                loss = self.criterion(outputs, targets,src_number) 
                batch_mean_loss = torch.mean(loss)

            if torch.isnan(batch_mean_loss):
                if self.rank ==0:
                    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py] Nan train loss detected. The previous train loss: {train_loss:.6f}")
                return float("nan")

            self.scaler.scale(batch_mean_loss).backward()

            if self.tp.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.tp.grad_clip_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            loss_sum = torch.sum(loss)
            if self.use_ddp:
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)

            accumulated_train_loss += loss_sum.item()
            total += loss.numel() * (self.world_size if self.use_ddp else 1)

            train_loss=accumulated_train_loss / total

            toc = time.time()
            if ((batch_idx-1)%self.print_every_n_batch == 0 or batch_idx == num_batch) and self.rank == 0:
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [train_regressor.py]      [Train] "
                      f"epoch: {epoch_idx:4d}/{self.tp.max_epoch} batch: {batch_idx:6d}/{num_batch} lr: {lr:.1e} "
                      f"loss: {accumulated_train_loss / total :11.4e} | ELA: {self.total_train_time+toc-tic:.3e}s",flush=True)
            if self.tp.onecycle is True:
                self.scheduler.step()
        if self.tp.onecycle is False:
            self.scheduler.step()
        return train_loss
    
    def validation(self):
        self.net.eval()
        accumulated_validation_loss = 0
        accumulated_validation_mse = 0
        total = 0
        with torch.no_grad():
            for _, (inputs, targets,src_number) in enumerate(self.validationloader,1):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.net(inputs)
                loss = self.criterion(outputs, targets, src_number)

                loss_sum = torch.sum(loss)

                loss_mse = AngleMSE(outputs,targets,src_number)

                if self.use_ddp:
                    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                    dist.all_reduce(loss_mse, op=dist.ReduceOp.SUM)
                    
                
                accumulated_validation_loss += loss_sum.item()
                accumulated_validation_mse += loss_mse.item()

                total += loss.numel() * (self.world_size if self.use_ddp else 1)
                 
        return accumulated_validation_loss/total , accumulated_validation_mse/total