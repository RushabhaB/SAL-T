import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Literal
import numpy as np


eps = 1e-8

def getPositionEmbedding(num_tokens,dim_model,device):
        position = torch.arange(num_tokens,device=device).unsqueeze(1) # Shape: (num_tokens, 1)

        # Create a tensor for the division term in the formula
        # 1 / (10000^(2i / dim_model))
        div_term = torch.exp(torch.arange(0, dim_model, 2, device=device) * (-math.log(10000.0) / dim_model))

        # Initialize the positional encoding matrix with zeros
        pe = torch.zeros(num_tokens, dim_model,device=device)

        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)

        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)


class _FirstTransformerLayer(nn.Module):
    """
    A custom implementation of the first transformer layer for SnapTF.
    This layer handles the initial projection from the input dimension (2*M)
    to the model's attention dimension (d_attn), as implied by the algorithm.
    """
    def __init__(self, d_input: int, d_attn: int, d_ff: int, is_big_model: bool = False):
        super().__init__()
        self.d_attn = d_attn
        self.is_big_model = is_big_model
        d_dim = d_attn if is_big_model else d_input

        self.w_q = nn.Linear(d_input, d_dim)
        self.w_k = nn.Linear(d_input, d_dim)
        self.w_v = nn.Linear(d_input, d_dim)
        self.norm1 = nn.LayerNorm(d_dim)
        
        self.linear1 = nn.Linear(d_dim, d_ff)
        self.linear2 = nn.Linear(d_ff, d_attn)
        self.norm2 = nn.LayerNorm(d_attn)

        if d_input != d_attn:
            self.residual_projection = nn.Linear(d_input, d_attn)
        else:
            self.residual_projection = nn.Identity()

    def forward(self, s0: torch.Tensor) -> torch.Tensor:
        
        q = self.w_q(s0)  # (B, T, d_attn)
        k = self.w_k(s0)  # (B, T, d_attn)
        v = self.w_v(s0)  # (B, T, d_attn)
        
        
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_attn)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_probs, v) # (B, T, d_attn)
        
        
        s0 = self.residual_projection(s0) if self.is_big_model else s0
        z1 = self.norm1(s0 + attn_output)
        
        
        ff_output = self.linear2(F.relu(self.linear1(z1)))
        
       
        z1_proj = z1 if self.is_big_model else self.residual_projection(z1)
        s1 = self.norm2( z1_proj+ ff_output)
        
        return s1

class SnapTF(nn.Module):
    """
    PyTorch implementation of the Snap-TF algorithm for DOA estimation.
    This version correctly handles the dimension change in the first layer.
    """
    def __init__(self, M: int, K: int, L: int = 3, d_attn: int = 96, d_ff: int = None, d_op: int = 200):
        super().__init__()

        if d_ff is None:
            d_ff = 4 * d_attn

        d_input = 2 * M

        self.first_layer = _FirstTransformerLayer(d_input, d_attn, d_ff,is_big_model=True)

        if L > 1:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_attn, nhead=1, dim_feedforward=d_ff, batch_first=True,dropout=0
            )
            self.remaining_layers = nn.TransformerEncoder(
                encoder_layer, num_layers=L - 1
            )
        else:
            self.remaining_layers = nn.Identity()

        # --- Output Block (Line 14) ---
        self.output_head = nn.Sequential(
            nn.Linear(d_attn, d_op),
            nn.ReLU(),
            nn.Linear(d_op, K)
        )
        
        self.M, self.K, self.d_attn = M, K, d_attn

    def forward(self, s0: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Snap-TF model.
        Args:
            y (torch.Tensor): Input tensor of received signal snapshots.
                              Shape: (Batch, M, T). Must be complex.
        Returns:
            torch.Tensor: Estimated DOAs. Shape: (Batch, K).
        """
        s0 = s0.permute(0, 2, 1).contiguous()
        s0 = torch.cat([s0.real, s0.imag], dim=-1)
        s1 = self.first_layer(s0)
        sL = self.remaining_layers(s1)
        q = torch.mean(sL, dim=1)
        theta_hat = self.output_head(q)

        return theta_hat


class SubBandSnapTF(nn.Module):
    """
    Processes a single sub-band of signal data [B, M, T] to produce a
    pooled feature vector q of shape [B, d_attn].
    This is a self-contained version of the SnapTF model from earlier.
    """
    def __init__(self, M: int, L: int, d_attn: int, d_ff: int, subband_model: Literal['SnapTF','SnapSubband_TF'] = 'SnapTF'
                ,freq_type:Literal['FiLM', 'concat',None] = None, is_big_model: bool = False):
        """
        Args:
            M (int): Number of sensors.
            L (int): Number of transformer layers for this sub-band processor.
            d_attn (int): Attention dimension.
            d_ff (int): Hidden dimension of the feed-forward networks.
        """
        super().__init__()
        d_model_in = 2*M
        self.subband_model = subband_model
        self.freq_type = freq_type

        
        factor = 2 if self.freq_type == 'concat' else 1
        if subband_model == 'SnapTF':
            layers = [
                _FirstTransformerLayer(d_model_in, d_attn, d_ff, is_big_model)
            ]
        else:
            layers = [nn.TransformerEncoderLayer(d_model=d_attn, nhead=1, dim_feedforward=d_ff, batch_first=True,dropout=0.1)]
        if L > 1:
            layers.extend([
                nn.TransformerEncoderLayer(d_model=factor * d_attn, nhead=1, dim_feedforward=factor * d_ff, batch_first=True,dropout = 0.1)
                for _ in range(L - 1)
            ])
        
        if subband_model == 'SnapSubband_TF':
            self.input_projection = nn.Linear(d_model_in, d_attn) if d_model_in != d_attn else nn.Identity()
        

        self.transformer_encoder = nn.ModuleList(layers)
        self.d_attn = d_attn
        self.d_model_in = d_model_in

    def forward(self, x: torch.Tensor, freq_embed: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            y_subband (torch.Tensor): Complex signal tensor for one sub-band.
                                      Shape: (B, M, T).

        Returns:
            torch.Tensor: Pooled feature vector q. Shape: (B, d_attn).
        """
        
        if self.subband_model == 'SnapSubband_TF':
            x = self.input_projection(x)

        for i,layer in enumerate(self.transformer_encoder):
            x = layer(x)
            if i==0:
                if self.freq_type == 'concat':
                    x = torch.concat([x,freq_embed],dim=-1)
                elif self.freq_type == 'FiLM':
                    x = x + freq_embed
        q = torch.mean(x, dim=1) 
        return q

# --- Building Block 2: The Main Multi-Band Model ---


class MultiBandDOAEstimator(nn.Module):
    """
    A full model to estimate Directions of Arrival (DoAs) from multi-band data.
    
    This model has two modes for processing sub-bands:
    1. 'shared': A single SnapTF model is used for all sub-bands.
    2. 'independent': A separate SnapTF model is instantiated for each sub-band.
    """
    def __init__(
        self,
        N_sensors: int,
        K_doas: int,
        N_transformer_layers_per_subband: int,
        N_transformer_layer_for_DoA: int,
        d_attn: int,
        d_ff_subband: int = 512,
        d_ff_doa: int = 512,
        N_sub_bands: int = 32,
        mode: Literal['shared', 'independent'] = 'shared',
        subband_model: Literal['SnapTF','SnapSubband_TF'] = 'SnapTF',
        freq_embedding: bool = False,
        freq_type: Literal['FiLM', 'concat',None] = None
    ):
        """
        Args:
            N_sub_bands (int): Number of frequency sub-bands.
            N_sensors (int): Number of antenna sensors (M).
            K_doas (int): Number of DoAs to estimate (output dimension).
            N_transformer_layers_per_subband (int): Number of transformer layers in each sub-band processor.
            N_transformer_layers_for_DoA (int): Number of transformer layers for the final DoA estimation.
            d_attn (int): The core attention dimension used throughout the model.
            d_ff_subband (int): FFN hidden dim for the sub-band processors.
            d_ff_doa (int): FFN hidden dim for the final DoA transformer.
            mode (str): 'shared' or 'independent' weight mode for sub-band processing.
        """
        super().__init__()
        assert mode in ['shared', 'independent'], "Mode must be 'shared' or 'independent'"
        self.mode = mode
        self.N_sub_bands = N_sub_bands
        self.freq_embedding = freq_embedding
        self.freq_type = freq_type if self.freq_embedding else None

            
        if self.mode == 'shared':
            self.sub_band_processor = SubBandSnapTF(N_sensors, N_transformer_layers_per_subband, d_attn, d_ff_subband, subband_model
                                                    ,freq_type=freq_type,is_big_model=True)
        else: # 'independent'
            self.sub_band_processors = nn.ModuleList([
                SubBandSnapTF(N_sensors, N_transformer_layers_per_subband, d_attn, d_ff_subband)
                for _ in range(N_sub_bands)
            ])

        factor = 2 if self.freq_type == 'concat' else 1
        self.cls_token = nn.Parameter(torch.randn(1, 1, factor * d_attn))
    

        doa_encoder_layer = nn.TransformerEncoderLayer(
            d_model=factor * d_attn, nhead=1, dim_feedforward=d_ff_doa, batch_first=True
        )
        self.doa_transformer = nn.TransformerEncoder(doa_encoder_layer, num_layers=N_transformer_layer_for_DoA)

        # --- Stage 3: Output MLP ---
        self.output_head = nn.Sequential(
            nn.LayerNorm(factor * d_attn),
            nn.Linear(factor * d_attn, factor * d_attn // 2),
            nn.ReLU(),
            nn.Linear(factor * d_attn // 2, K_doas)
        )
        self.final_activation = nn.Tanh()
        self.range_scaler = math.pi / 2.0
    


    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y (torch.Tensor): Input tensor of shape (B, N_sub_bands, N_sensors, T).

        Returns:
            torch.Tensor: Estimated DoAs, shape (B, K_doas).
        """
        B, N_sensors, N_sb, T = y.shape
        
        if not y.is_complex():
            raise TypeError("Input y_subband must be a complex tensor.")
        y = y.permute(0,2,3,1)
        y = torch.cat([y.real, y.imag], dim=-1) # Shape: (B, N_sub, T, 2*M)

        if self.freq_embedding:
            freq_indices = torch.arange(N_sb, device=y.device).unsqueeze(-1)
            freq_embedding = self.freq_embedding(freq_indices.float()) # N_sub_band, freq_dim
            freq_embedding = (freq_embedding/torch.linalg.norm(freq_embedding,dim=-1,keepdim=True)) * np.sqrt(freq_embedding.shape[-1])
            freq_embedding = freq_embedding.unsqueeze(0)*torch.linalg.norm(y,dim=[-2,-1]).unsqueeze(-1)/np.sqrt(y.shape[-2] * y.shape[-1])
            freq_embedding = freq_embedding.unsqueeze(2).expand(-1,-1,T,-1)
        
        q_vectors = []
        if self.mode == 'shared':
            for i in range(N_sb):
                if self.freq_embedding:
                    q = self.sub_band_processor(y[:, i, :, :], freq_embedding[:,i,:,:]) # Providing subband input along with freq embedding
                else:
                    q = self.sub_band_processor(y[:, i, :, :])
                q_vectors.append(q)
        else: 
            for i in range(N_sb):
                q = self.sub_band_processors[i](y[:, i, :, :], freq_embedding[:,i,:,:])
                q_vectors.append(q)
        
        
        x = torch.stack(q_vectors, dim=1) # Shape: (B, N_sub_bands, d_attn)
        pos_embed = getPositionEmbedding(N_sb,x.shape[-1],x.device)
        x += pos_embed

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) # Shape: (B, N_sub_bands + 1, d_attn)
        x = self.doa_transformer(x)

        cls_output = x[:, 0] 
        doas = self.output_head(cls_output)
        
        return doas #self.final_activation(doas) * self.range_scaler

class MultiBandFixedDOAEstimator(nn.Module):
    def __init__(
        self,
        N_sensors: int,
        K_doas: int,
        N_transformer_layers_per_subband: int,
        N_transformer_layer_for_DoA: int,
        d_attn: int,
        d_ff_subband: int = 512,
        d_ff_doa: int = 512,
        N_sub_bands: int = 32
    ):
        """
        Args:
            N_sub_bands (int): Number of frequency sub-bands.
            N_sensors (int): Number of antenna sensors (M).
            K_doas (int): Number of DoAs to estimate (output dimension).
            N_transformer_layers_per_subband (int): Number of transformer layers in each sub-band processor.
            N_transformer_layers_for_DoA (int): Number of transformer layers for the final DoA estimation.
            d_attn (int): The core attention dimension used throughout the model.
            d_ff_subband (int): FFN hidden dim for the sub-band processors.
            d_ff_doa (int): FFN hidden dim for the final DoA transformer.
        """
        super().__init__()
        self.N_sub_bands = N_sub_bands

        d_model_in = 2 * N_sensors
        if d_ff_subband == None:
            d_ff_subband = 4 * d_attn

        self.embedFreqData = nn.ModuleList(
            [_FirstTransformerLayer(d_model_in, d_attn, d_ff_subband,is_big_model=False) for _ in range(self.N_sub_bands)]
        )

        layers = []
        if N_transformer_layers_per_subband > 1:
            layers.extend([
                nn.TransformerEncoderLayer(d_model=d_attn, nhead=1, dim_feedforward=d_ff_subband, batch_first=True,dropout = 0.1)
                for _ in range(N_transformer_layers_per_subband-1)
            ])
        self.subband_layers = nn.ModuleList(layers)
        self.N_transformer_layers_per_subband = N_transformer_layers_per_subband

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_attn))
        doa_encoder_layer = nn.TransformerEncoderLayer(
            d_model= d_attn, nhead=1, dim_feedforward=d_ff_doa, batch_first=True
        )
        self.doa_transformer = nn.TransformerEncoder(doa_encoder_layer, num_layers=N_transformer_layer_for_DoA)

        self.output_head = nn.Sequential(
            nn.LayerNorm( d_attn),
            nn.Linear(d_attn, d_attn//2),
            nn.ReLU(),
            nn.Linear(d_attn //2, K_doas)
        )
        
        self.final_activation = nn.Tanh()
        self.range_scaler = math.pi / 2.0
    

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y (torch.Tensor): Input tensor of shape (B, N_sub_bands, N_sensors, T).

        Returns:
            torch.Tensor: Estimated DoAs, shape (B, K_doas).
        """
        B, N_sensors, N_sb, T = y.shape
        
        if not y.is_complex():
            raise TypeError("Input y_subband must be a complex tensor.")
        y = y.permute(0,2,3,1)
        y = torch.cat([y.real, y.imag], dim=-1) if not self.use_complex else y # Shape: (B, N_sub, T, 2*M)

        q_vectors = []
        for i in range(N_sb):
            q = self.embedFreqData[i](y[:, i, :, :]) # Embedding the freqeuncy data
            q = torch.cat([q.real, q.imag], dim=-1) if q.is_complex() else q
            for j in range(self.N_transformer_layers_per_subband-1): # Passing it through the transformer
                q = self.subband_layers[j](q)
            q = torch.mean(q,dim=-2) # Averaging over the time domain
            q_vectors.append(q)
        

        x = torch.stack(q_vectors, dim=1) # Shape: (B, N_sub_bands, d_attn)
        pos_embed = getPositionEmbedding(N_sb,x.shape[-1],x.device)
        x += pos_embed

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) # Shape: (B, N_sub_bands + 1, d_attn)

        x = self.doa_transformer(x)

        cls_output = x[:, 0] # Extract the output corresponding to the CLS token
        doas = self.output_head(cls_output)
        
        return doas #self.final_activation(doas) * self.range_scaler


def MultiBandDOA_Shared_L_sb_3_L_DoA_4(N_sensors: int, K_doas: int):
    return MultiBandDOAEstimator(N_sensors=N_sensors, K_doas=K_doas,  N_transformer_layers_per_subband=3, 
                                 N_transformer_layer_for_DoA=4, d_attn=128,
                                 d_ff_subband= 4 * 128,d_ff_doa= 4 * 128, mode='shared',subband_model='SnapSubband_TF')

def MultiBandDOA_Shared_Snap_TF_L_sb_3_L_DoA_3(N_sensors: int, K_doas: int):
    return MultiBandDOAEstimator(N_sensors=N_sensors, K_doas=K_doas, N_transformer_layers_per_subband=3, N_transformer_layer_for_DoA=3, d_attn=96,
                                 d_ff_subband= 4 * 96,d_ff_doa= 200, mode='shared',subband_model='SnapTF')

def MultiBandDOA_Shared_Snap_TF_freq_embed_concat_L_sb_3_L_DoA_3(N_sensors: int, K_doas: int):
    return MultiBandDOAEstimator(N_sensors=N_sensors, K_doas=K_doas, N_transformer_layers_per_subband=3, N_transformer_layer_for_DoA=3, d_attn=96,
                                 d_ff_subband= 4 * 96,d_ff_doa= 200, mode='shared',subband_model='SnapTF',freq_embedding=True, freq_type='concat')

def MultiBandDOA_Shared_Snap_TF_freq_embed_add_L_sb_3_L_DoA_3(N_sensors: int, K_doas: int):
    return MultiBandDOAEstimator(N_sensors=N_sensors, K_doas=K_doas, N_transformer_layers_per_subband=3, N_transformer_layer_for_DoA=3, d_attn=96,
                                 d_ff_subband= 4 * 96,d_ff_doa= 200, mode='shared',subband_model='SnapTF',freq_embedding=True, freq_type='FiLM')

def MultiBandDOA_Shared_Snap_TF_L_sb_2_L_DoA_2(N_sensors: int, K_doas: int):
    return MultiBandDOAEstimator(N_sensors=N_sensors, K_doas=K_doas, N_transformer_layers_per_subband=2, N_transformer_layer_for_DoA=2, d_attn=96,
                                 d_ff_subband= 4 * 96,d_ff_doa= 200, mode='shared',subband_model='SnapTF')

def MultiBandFixedDOAEstimator_N_sb_32_Lsb_3_LDoA_3(N_sensors:int, K_doas:int):
    return MultiBandFixedDOAEstimator(N_sensors=N_sensors, K_doas=K_doas,N_transformer_layer_for_DoA=3,N_transformer_layers_per_subband=3,
                                      d_attn=96,d_ff_subband=4*96,d_ff_doa=200,N_sub_bands=32)

def MultiBandFixedDOAEstimator_Complex_N_sb_32_Lsb_3_LDoA_3(N_sensors:int, K_doas:int):
    return MultiBandFixedDOAEstimator(N_sensors=N_sensors, K_doas=K_doas,N_transformer_layer_for_DoA=3,N_transformer_layers_per_subband=3,
                                      d_attn=96,d_ff_subband=4*96,d_ff_doa=200,N_sub_bands=32,use_complex=True)

def MultiBandDOA_Independent_sb_8_L_sb_3_L_DoA_4(N_sensors: int, K_doas: int):
    return MultiBandDOAEstimator(N_sensors=N_sensors, K_doas=K_doas, N_transformer_layers_per_subband=3, 
                                 N_transformer_layer_for_DoA=4, mode='independent', N_sub_bands=8)

def NarrowBand_NN_L_6(N_sensors: int, K_doas: int):
    return SnapTF(M = N_sensors, K = K_doas, L = 6, d_attn = 96, d_ff = None, d_op =200)

def NarrowBand_NN_Large(N_sensors: int, K_doas: int):
    return SnapTF(M = N_sensors, K = K_doas, L = 4, d_attn = 128, d_ff = None, d_op =200)


model_dict = {
    'MultiBandDOA_Shared_L_sb_3_L_DoA_4': MultiBandDOA_Shared_L_sb_3_L_DoA_4,
    'MultiBandFixedDOAEstimator_N_sb_32_Lsb_3_LDoA_3': MultiBandFixedDOAEstimator_N_sb_32_Lsb_3_LDoA_3,
    'MultiBandFixedDOAEstimator_Complex_N_sb_32_Lsb_3_LDoA_3': MultiBandFixedDOAEstimator_Complex_N_sb_32_Lsb_3_LDoA_3,
    'MultiBandDOA_Independent_sb_8_L_sb_3_L_DoA_4': MultiBandDOA_Independent_sb_8_L_sb_3_L_DoA_4,
    'MultiBandDOA_Shared_SnapTF_L_sb_3_L_DoA_3': MultiBandDOA_Shared_Snap_TF_L_sb_3_L_DoA_3,
    'MultiBandDOA_Shared_SnapTF_freq_embed_concat_L_sb_3_L_DoA_3': MultiBandDOA_Shared_Snap_TF_freq_embed_concat_L_sb_3_L_DoA_3,
    'MultiBandDOA_Shared_SnapTF_freq_embed_add_L_sb_3_L_DoA_3': MultiBandDOA_Shared_Snap_TF_freq_embed_add_L_sb_3_L_DoA_3,
    'MultiBandDOA_Shared_SnapTF_L_sb_2_L_DoA_2': MultiBandDOA_Shared_Snap_TF_L_sb_2_L_DoA_2,
    'NarrowBand_NN_L_6': NarrowBand_NN_L_6,
    'NarrowBand_NN_Large': NarrowBand_NN_Large

}

# --- Unit Test ---
if __name__ == '__main__':
    # Define model hyperparameters
    B = 4               # Batch size
    N_SUB_BANDS = 32     # Number of sub-bands
    N_SENSORS = 10      # Number of antennas (M)
    T_SNAPSHOTS = 4   # Number of time snapshots
    K_DOAS = 3          # Number of DoAs to estimate
    D_ATTN = 128        # Core attention dimension
    L_SUBBAND = 3       # Layers in each sub-band SnapTF
    L_DOA = 3           # Layers in the final DoA transformer


    sub_space_net_flag = True  # Set to True to test SubspaceNet

    # Create a dummy input tensor
    if sub_space_net_flag:
        B = 2
        N_SENSORS = 8
        T_SNAPSHOTS = 100
        dummy_input = torch.randn(B, 50, 2*N_SENSORS, N_SENSORS)
    else:
        dummy_input = torch.randn(B, N_SENSORS, N_SUB_BANDS, T_SNAPSHOTS, dtype=torch.cfloat)

    print("--- Testing 'shared' mode ---")
    alt_flag = False
    try:
        if alt_flag:
            shared_model = model_dict['MultiBandFixedDOAEstimator_Complex_N_sb_32_Lsb_3_LDoA_3'](
                N_sensors=N_SENSORS,
                K_doas=K_DOAS)
        elif not sub_space_net_flag:

            shared_model = MultiBandDOAEstimator(
                N_sensors=N_SENSORS,
                K_doas=K_DOAS,
                N_transformer_layers_per_subband=L_SUBBAND,
                N_transformer_layer_for_DoA=L_DOA,
                d_attn=D_ATTN,
                d_ff_subband=4 * D_ATTN,
                d_ff_doa=4 * D_ATTN,
                mode='shared',
                subband_model='SnapTF',
                freq_embedding=True,
                freq_type='concat'
            )
        else:
            shared_model = model_dict['SubSpaceNet_tau_50'](N_sensors=N_SENSORS, K_doas=K_DOAS)
        
        output_shared = shared_model(dummy_input)
        
        print(f"Model instantiated successfully.")
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output_shared.shape}")
        assert output_shared.shape == (B, K_DOAS)
        print("✅ Output shape is correct.")
        
        # Check if output is within range [-pi/2, pi/2]
        assert torch.all(output_shared >= -math.pi/2) and torch.all(output_shared <= math.pi/2)
        print("✅ Output values are within the correct range.")

    except Exception as e:
        print(f"❌ Error in 'shared' mode: {e}")

    print("\n" + "-"*30 + "\n")

    print("--- Testing 'independent' mode ---")
    try:
        independent_model = MultiBandDOAEstimator(
            N_sensors=N_SENSORS,
            K_doas=K_DOAS,
            N_transformer_layers_per_subband=L_SUBBAND,
            N_transformer_layer_for_DoA=L_DOA,
            d_attn=D_ATTN,
            d_ff_subband=4 * D_ATTN,
            d_ff_doa=4 * D_ATTN,
            mode='independent',
            subband_model='SnapTF',
            freq_embedding=True,
            freq_type='concat'
        )

        output_independent = independent_model(dummy_input)

        print(f"Model instantiated successfully.")
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output_independent.shape}")
        assert output_independent.shape == (B, K_DOAS)
        print("✅ Output shape is correct.")
        
        # Check if output is within range [-pi/2, pi/2]
        assert torch.all(output_independent >= -math.pi/2) and torch.all(output_independent <= math.pi/2)
        print("✅ Output values are within the correct range.")

    except Exception as e:
        print(f"❌ Error in 'independent' mode: {e}")

