# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

from functools import partial

import util.logging as logging
import timm
import torch
import torch.nn as nn
from util import video_vit_new
from util.logging import master_print as print
from util.pos_embed import get_3d_sincos_pos_embed, positionalencoding1d
from timm.models.vision_transformer import PatchEmbed, Block
from util.layers import SpatialTransformer, Decoder, AffTransformer
import torch.nn.functional as F
from typing import Optional


class MaskedAutoencoderViT(nn.Module):
    """Masked Autoencoder with VisionTransformer backbone"""

    def __init__(
        self,
        ## T1 config
        img_size=224,
        patch_size=16,
        in_chans=1,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
        norm_pix_loss=False,
        num_frames=16,
        t_patch_size=4,
        patch_embed=video_vit_new.PatchEmbed,
        encoder_block=video_vit_new.BlockAttn,
        decoder_block=video_vit_new.BlockAttn,
        uni_block=video_vit_new.BlockAttn,
        encoder_attn="AttentionOrg",
        decoder_attn="AttentionOrg",
        mask_type='st',
        no_qkv_bias=False,
        learnable_pos_embed=False,
        sep_pos_embed=False,
        trunc_init=False,

        ## fMRI config
        # Affinity Feature
        aff_embed_dim = 512,
        aff_num_heads = 4,
        aff_num_layers = 2,

        # Spatial Feature Learning
        sf_embed_dim = 1024, # 256
        sf_num_heads = 4,
        sf_num_layers = 4,

        # Deocder
        # decoder_embed_dim = 512, # 64
        decoder_num_heads_fmri = 4,
        decoder_num_layers = 2,

        # General
        mask_ratio = 0.5,
        num_time_points_seg = 20,
        timeseries_sz = 200,
        # important_mask_ratio = 0.9,
        max_num_pos = 1024,
        ratio_highest_attention = 0.1,
        node_sz = 424,

        uniencoder_depth = 2,
        **kwargs,
    ):
        super().__init__()
        self.trunc_init = trunc_init
        self.sep_pos_embed = sep_pos_embed
        self.embed_dim = embed_dim

        encoder_attn_func = video_vit_new.__dict__[encoder_attn]
        decoder_attn_func = video_vit_new.__dict__[decoder_attn]

        # --------------------------------------------------------------------------
        # T1 encoder specifics
        self.patch_embed = patch_embed(
            img_size,
            patch_size,
            in_chans,
            embed_dim,
            num_frames,
            t_patch_size,
        )
        num_patches = self.patch_embed.num_patches
        input_size = self.patch_embed.input_size
        self.input_size = input_size
        self.mask_type = mask_type

        decoder_attn_func = video_vit_new.__dict__[decoder_attn]
        encoder_attn_func = video_vit_new.__dict__[encoder_attn]

        self.learnable_pos_embed = learnable_pos_embed
        # self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if sep_pos_embed:
            self.pos_embed_spatial = nn.Parameter(
                torch.zeros(
                    1, input_size[1] * input_size[2], embed_dim
                )
            )
            self.pos_embed_temporal = nn.Parameter(
                torch.zeros(1, input_size[0], embed_dim)
            )
        else:
            if learnable_pos_embed:
                self.pos_embed = nn.Parameter(
                    torch.zeros(1, num_patches, embed_dim), requires_grad=True
                )  # fixed sin-cos embedding
            else:
                self.pos_embed = nn.Parameter(
                    torch.zeros(1, num_patches, embed_dim), requires_grad=False
                )  # fixed sin-cos embedding

        assert "RelPos" not in encoder_attn, "Not support RelPos for MAE model"
        self.blocks = nn.ModuleList(
            [
                encoder_block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=not no_qkv_bias,
                    qk_scale=None,
                    norm_layer=norm_layer,
                    attn_func=encoder_attn_func,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # T1 decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.mask_token_t1 = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        if sep_pos_embed:
            self.decoder_pos_embed_spatial = nn.Parameter(
                torch.zeros(
                    1, input_size[1] * input_size[2], decoder_embed_dim
                )
            )
            self.decoder_pos_embed_temporal = nn.Parameter(
                torch.zeros(1, input_size[0], decoder_embed_dim)
            )
        else:
            if learnable_pos_embed:
                self.decoder_pos_embed = nn.Parameter(
                    torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=True
                )  # fixed sin-cos embedding
            else:
                self.decoder_pos_embed = nn.Parameter(
                    torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=False
                )  # fixed sin-cos embedding

        self.decoder_blocks = nn.ModuleList(
            [
                decoder_block(
                    decoder_embed_dim,
                    decoder_num_heads,
                    mlp_ratio,
                    qkv_bias=not no_qkv_bias,
                    qk_scale=None,
                    norm_layer=norm_layer,
                    attn_func=decoder_attn_func,
                )
                for i in range(decoder_depth)
            ]
        )

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim, t_patch_size * patch_size ** 2 * in_chans, bias=True
        )  # decoder to patch
        # --------------------------------------------------------------------------

        self.norm_pix_loss = norm_pix_loss


        # --------------------------------------------------------------------------
        # fMRI specifics
        self.num_nodes = node_sz
        self.num_time_points = timeseries_sz
        self.num_time_points_seg = num_time_points_seg
        self.mask_ratio = mask_ratio
        self.num_patch_tokens = timeseries_sz // num_time_points_seg
        self.ratio_highest_attention = ratio_highest_attention
        # self.important_mask_ratio = important_mask_ratio

        self.gap = nn.AdaptiveAvgPool1d(1)
        # Affinity
        self.linear0 = nn.Linear(self.num_time_points, aff_embed_dim)
        self.aff_transformer = AffTransformer(aff_embed_dim, aff_num_heads, aff_num_layers)
        self.aff_pos = nn.Parameter(torch.zeros(1, self.num_nodes, aff_embed_dim), requires_grad=False)

        # T1 Affinity (spatial patches affinity)
        # number of spatial patches per frame
        self.num_spatial_patches = input_size[1] * input_size[2]
        self.aff_t1_linear = nn.Linear(self.embed_dim, aff_embed_dim)
        self.aff_t1_transformer = AffTransformer(aff_embed_dim, aff_num_heads, aff_num_layers)
        self.aff_t1_pos = nn.Parameter(torch.zeros(1, self.num_spatial_patches, aff_embed_dim), requires_grad=False)

        # num_time_points_seg -> sf_embed_dim
        self.linear1 = nn.Linear(self.num_time_points_seg, sf_embed_dim)
        # spatial feature learning
        self.sf_pos_embed = nn.Parameter(torch.zeros(1, self.num_nodes, sf_embed_dim), requires_grad=False)
        self.tf_pos_embed = nn.Parameter(torch.zeros(1, self.num_patch_tokens, sf_embed_dim), requires_grad=False)
        self.sfl = SpatialTransformer(sf_embed_dim, sf_num_heads, sf_num_layers)
        

        # tf_embed_dim -> dec_embed_dim
        self.linear3 = nn.Linear(sf_embed_dim, decoder_embed_dim)
        # decoder for reconstruction

        self.decoder_spos_embed = nn.Parameter(torch.zeros(1, self.num_nodes, decoder_embed_dim), requires_grad=False)
        self.decoder_tpos_embed = nn.Parameter(torch.zeros(1, self.num_patch_tokens, decoder_embed_dim), requires_grad=False)
        self.decoder = Decoder(decoder_embed_dim, decoder_num_heads_fmri, decoder_num_layers)

        # Final Projection Head
        self.decoder_pred1 = nn.Linear(
            in_features=decoder_embed_dim,
            out_features=decoder_embed_dim // 2,
            bias=True,
        )
        self.decoder_pred_nonlinearity = nn.LeakyReLU(0.1)
        self.decoder_pred2 = nn.Linear(
            in_features=decoder_embed_dim // 2,
            out_features=self.num_time_points_seg,  # Predict each token into the number of timepoints patched together
            bias=True,
        )
        # self.head = nn.Linear(cfg.decoder_embed_dim, self.num_time_points_seg)

        self.mask_token_fmri = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim), requires_grad=True)
        num_patches_fmri = self.num_nodes * self.num_patch_tokens

        # --------------------------------------------------------------------------
        # general specifics
        # unified branch
        self.uni_blocks = nn.ModuleList([uni_block(embed_dim, num_heads, mlp_ratio, 
                                        qkv_bias=not no_qkv_bias, qk_scale=None, 
                                        norm_layer=norm_layer) for _ in range(uniencoder_depth)])
        self.uni_norm = norm_layer(embed_dim)


        self.initialize_weights()

        print(f"==== T1_num_patches {num_patches} ====\t==== fmri_num_patches {num_patches_fmri} ====")
        print("model initialized")

    def initialize_weights(self):
        # initialization T1 specifics
        # initialize (and freeze) pos_embed by sin-cos embedding
        if self.sep_pos_embed:
            torch.nn.init.trunc_normal_(self.pos_embed_spatial, std=0.02)
            torch.nn.init.trunc_normal_(self.pos_embed_temporal, std=0.02)

            torch.nn.init.trunc_normal_(self.decoder_pos_embed_spatial, std=0.02)
            torch.nn.init.trunc_normal_(self.decoder_pos_embed_temporal, std=0.02)
        else:
            if self.learnable_pos_embed:
                # torch.nn.init
                torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
                torch.nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
            else:
                pos_embed = get_3d_sincos_pos_embed(
                    self.pos_embed.shape[-1],
                    self.patch_embed.grid_size,
                    self.patch_embed.t_grid_size,
                    cls_token=False,
                )
                self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

                decoder_pos_embed = get_3d_sincos_pos_embed(
                    self.decoder_pos_embed.shape[-1],
                    self.patch_embed.grid_size,
                    self.patch_embed.t_grid_size,
                    cls_token=False,
                )
                self.decoder_pos_embed.data.copy_(
                    torch.from_numpy(decoder_pos_embed).float().unsqueeze(0)
                )

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        if self.trunc_init:
            torch.nn.init.trunc_normal_(w)
            torch.nn.init.trunc_normal_(self.mask_token_t1, std=0.02)
        else:
            torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
            # torch.nn.init.normal_(self.cls_token, std=.02)
            torch.nn.init.normal_(self.mask_token_t1, std=0.02)


        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

        # initialization fmri specifics
        aff_pos = positionalencoding1d(self.aff_pos.shape[-1], self.aff_pos.shape[-2])
        self.aff_pos.data.copy_(aff_pos.float().unsqueeze(0))

        # initialize T1 affinity positional embedding
        aff_t1_pos = positionalencoding1d(self.aff_t1_pos.shape[-1], self.aff_t1_pos.shape[-2])
        self.aff_t1_pos.data.copy_(aff_t1_pos.float().unsqueeze(0))

        sf_pos_embed = positionalencoding1d(self.sf_pos_embed.shape[-1], self.sf_pos_embed.shape[-2])
        self.sf_pos_embed.data.copy_(sf_pos_embed.float().unsqueeze(0))

        tf_pos_embed = positionalencoding1d(self.tf_pos_embed.shape[-1], self.tf_pos_embed.shape[-2])
        self.tf_pos_embed.data.copy_(tf_pos_embed.float().unsqueeze(0))


        decoder_spos_embed = positionalencoding1d(self.decoder_spos_embed.shape[-1], self.decoder_spos_embed.shape[-2])
        self.decoder_spos_embed.data.copy_(decoder_spos_embed.float().unsqueeze(0))

        decoder_tpos_embed = positionalencoding1d(self.decoder_tpos_embed.shape[-1], self.decoder_tpos_embed.shape[-2])
        self.decoder_tpos_embed.data.copy_(decoder_tpos_embed.float().unsqueeze(0))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        # torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token_fmri, std=.02)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            if self.trunc_init:
                nn.init.trunc_normal_(m.weight, std=0.02)
            else:
                torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def AffinityModel(self, sequence):

        x = self.linear0(sequence.float())

        sequence_pos_embed = self.aff_pos
        x = x + sequence_pos_embed # spatial embedding
        _, relation = self.aff_transformer(x)

        batch_size, roi_size, _ = relation.shape
        attn_matrix_sym = torch.zeros_like(relation)
        for i in range(batch_size):
            matrix = relation[i]  
            matrix_sym = (matrix + matrix.T) / 2   
            matrix_sym.fill_diagonal_(1)  
            attn_matrix_sym[i] = matrix_sym

        return attn_matrix_sym

    def AffinityModel_T1(self, spatial_tokens):
        """
        spatial_tokens: [batch, num_spatial_patches, embed_dim]
        returns: attn matrix [batch, num_spatial_patches, num_spatial_patches]
        """
        x = self.aff_t1_linear(spatial_tokens.float())

        sequence_pos_embed = self.aff_t1_pos
        x = x + sequence_pos_embed
        _, relation = self.aff_t1_transformer(x)

        batch_size, roi_size, _ = relation.shape
        attn_matrix_sym = torch.zeros_like(relation)
        for i in range(batch_size):
            matrix = relation[i]
            matrix_sym = (matrix + matrix.T) / 2
            matrix_sym.fill_diagonal_(1)
            attn_matrix_sym[i] = matrix_sym

        return attn_matrix_sym
    
    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        N, _, T, H, W = imgs.shape
        p = self.patch_embed.patch_size[0]
        u = self.patch_embed.t_patch_size
        assert H == W and H % p == 0 and T % u == 0
        h = w = H // p
        t = T // u

        x = imgs.reshape(shape=(N, 1, t, u, h, p, w, p))
        x = torch.einsum("nctuhpwq->nthwupqc", x)
        x = x.reshape(shape=(N, t * h * w, u * p ** 2 * 1))
        self.patch_info = (N, T, H, W, p, u, t, h, w)
        return x

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 *3)
        imgs: (N, 3, H, W)
        """
        N, T, H, W, p, u, t, h, w = self.patch_info

        x = x.reshape(shape=(N, t, h, w, u, p, p, 1))

        x = torch.einsum("nthwupqc->nctuhpwq", x)
        imgs = x.reshape(shape=(N, 1, T, H, W))
        return imgs

    def random_masking_T1(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(
            noise, dim=1
        )  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def random_masking_fmri(self, sequence, mask_ratio, noise=None):
        """
        Perform per-sample random masking by per-sample shuffling. Per-sample shuffling is done by argsort random
        noise.

        Args:
            sequence (`torch.LongTensor` of shape `(batch_size, sequence_length, dim)`)
            noise (`torch.FloatTensor` of shape `(batch_size, sequence_length)`, *optional*) which is
                mainly used for testing purposes to control randomness and maintain the reproducibility
        """
        # Flatten num_brain_voxels and window_len dimensions
        sequence = torch.flatten(sequence, start_dim=1, end_dim=2)  # --> [batch, seq, hidden_size]

        batch_size, seq_length, dim = sequence.shape
        len_keep = int(seq_length * (1 - mask_ratio))

        if noise is None:
            noise = torch.rand(batch_size, seq_length, device=sequence.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        sequence_unmasked = torch.gather(sequence, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, dim))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([batch_size, seq_length], device=sequence.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return sequence_unmasked, mask, ids_restore

    def FC_guided_masking(self, sequence, mask_ratio, attn, important_mask_ratio, ratio_highest_attention):

        # 在脚本入口调用
        import os, random, numpy as np
        def set_global_seed(seed: int, cuda_deterministic: bool = True):
            os.environ['PYTHONHASHSEED'] = str(seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)               # CPU
            torch.cuda.manual_seed(seed)          # single-GPU
            torch.cuda.manual_seed_all(seed)      # multi-GPU
            # DataLoader reproducible shuffling: create Generator and pass to DataLoader (示例在下)
            # 禁用 cudnn 的非确定性加速，开启确定性算法（可能会变慢或某些算子报错）
            if cuda_deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                # For better determinism with some CUDA ops (PyTorch >=1.8)
                os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # 或 ':16:8'，取决于 CUDA/PyTorch 版本
                try:
                    torch.use_deterministic_algorithms(True)
                except Exception:
                    # 旧版本可能没有该 API
                    pass

        # set_global_seed(42)

        # Reshape sequence
        # sequence = sequence.permute(0, 2, 1, 3).float()
        batch_size, num_nodes, num_patch_tokens, num_time_points_seg = sequence.shape
        sequence = torch.flatten(sequence, start_dim=1, end_dim=2)  # [batch, seq_length, dim]
        _, seq_length, _ = sequence.shape
        ids = torch.arange(seq_length, device=sequence.device).unsqueeze(0).repeat(batch_size, 1)

        # Calculate important voxels based on attention weights
        attn_weights = torch.sum(attn, dim=1) - torch.diagonal(attn, offset=0, dim1=1, dim2=2)  # [batch, num_patch_tokens]
        top_k = int(ratio_highest_attention * num_nodes)
        _, important_indices = attn_weights.topk(top_k, dim=1)  # [batch, top_k]

        # Get non-important node indices
        all_indices = torch.arange(num_nodes, device=attn.device).unsqueeze(0).repeat(batch_size, 1)
        non_important_indices = torch.stack([
            all_indices[i][~torch.isin(all_indices[i], important_indices[i])]
            for i in range(batch_size)
        ])  # [batch, num_nodes - top_k]

        # Expand indices to account for patches
        patch_offsets = torch.arange(0, num_patch_tokens, device=sequence.device).view(1, 1, -1)
        important_ids = (important_indices.unsqueeze(-1) * num_patch_tokens + patch_offsets).reshape(batch_size, -1)
        unimportant_ids = (non_important_indices.unsqueeze(-1) * num_patch_tokens + patch_offsets).reshape(batch_size, -1)
        important_length = important_ids.shape[1]
        unimportant_length = unimportant_ids.shape[1]

        for i in range(batch_size):
            important_ids[i] = important_ids[i][torch.randperm(important_length)]
            unimportant_ids[i] = unimportant_ids[i][torch.randperm(unimportant_length)]

        important_mask_count = int(important_length * important_mask_ratio)
        unimportant_mask_count = int(unimportant_length * mask_ratio)
        
        important_mask_ids = important_ids[:, :important_mask_count]
        unimportant_mask_ids = unimportant_ids[:, :unimportant_mask_count]

        masked_ids = torch.cat([important_mask_ids, unimportant_mask_ids], dim=1)

        mask = torch.zeros((batch_size, seq_length), device=sequence.device, dtype=torch.int)
        for b in range(batch_size):
            mask[b, masked_ids[b]] = 1

        remaining_ids = []
        for b in range(batch_size):
            remaining_ids.append(torch.tensor(list(set(range(seq_length)) - set(masked_ids[b].cpu().numpy())), device=sequence.device))
        remaining_ids = torch.stack(remaining_ids)

        restore_ids = []
        for b in range(batch_size):
            combined_ids = torch.cat([remaining_ids[b], masked_ids[b]])
            restore_ids.append(torch.argsort(combined_ids))
        restore_ids = torch.stack(restore_ids)

        sequence_unmasked = torch.gather(sequence, dim=1, index=remaining_ids.unsqueeze(-1).expand(-1, -1, sequence.size(-1)))

        return sequence_unmasked, mask, restore_ids

    def affinity_t1_guided_masking(self, sequence, mask_ratio, attn, important_mask_ratio, ratio_highest_attention):
        """
        sequence: [batch, T, num_spatial_patches, dim]
        attn: [batch, num_spatial_patches, num_spatial_patches]
        returns: sequence_unmasked, mask, restore_ids
        """
        # Ensure node-major ordering: (num_spatial_patches, T)
        batch_size, T, num_nodes, dim = sequence.shape
        # permute to [batch, num_nodes, T, dim]
        sequence_perm = sequence.permute(0, 2, 1, 3).contiguous()
        sequence_flat = torch.flatten(sequence_perm, start_dim=1, end_dim=2)  # [batch, seq_length, dim]
        _, seq_length, _ = sequence_flat.shape

        ids = torch.arange(seq_length, device=sequence.device).unsqueeze(0).repeat(batch_size, 1)

        # Calculate important spatial patches based on attention weights
        attn_weights = torch.sum(attn, dim=1) - torch.diagonal(attn, offset=0, dim1=1, dim2=2)  # [batch, num_nodes]
        top_k = int(ratio_highest_attention * num_nodes)
        _, important_indices = attn_weights.topk(top_k, dim=1)  # [batch, top_k]

        # Get non-important node indices
        all_indices = torch.arange(num_nodes, device=attn.device).unsqueeze(0).repeat(batch_size, 1)
        non_important_indices = torch.stack([
            all_indices[i][~torch.isin(all_indices[i], important_indices[i])]
            for i in range(batch_size)
        ])  # [batch, num_nodes - top_k]

        # Expand indices to account for time dimension
        time_offsets = torch.arange(0, T, device=sequence.device).view(1, 1, -1)
        important_ids = (important_indices.unsqueeze(-1) * T + time_offsets).reshape(batch_size, -1)
        unimportant_ids = (non_important_indices.unsqueeze(-1) * T + time_offsets).reshape(batch_size, -1)
        important_length = important_ids.shape[1]
        unimportant_length = unimportant_ids.shape[1]

        for i in range(batch_size):
            important_ids[i] = important_ids[i][torch.randperm(important_length)]
            unimportant_ids[i] = unimportant_ids[i][torch.randperm(unimportant_length)]

        important_mask_count = int(important_length * important_mask_ratio)
        unimportant_mask_count = int(unimportant_length * mask_ratio)

        important_mask_ids = important_ids[:, :important_mask_count]
        unimportant_mask_ids = unimportant_ids[:, :unimportant_mask_count]

        masked_ids = torch.cat([important_mask_ids, unimportant_mask_ids], dim=1)

        mask = torch.zeros((batch_size, seq_length), device=sequence.device, dtype=torch.int)
        for b in range(batch_size):
            mask[b, masked_ids[b]] = 1

        remaining_ids = []
        for b in range(batch_size):
            remaining_ids.append(torch.tensor(list(set(range(seq_length)) - set(masked_ids[b].cpu().numpy())), device=sequence.device))
        remaining_ids = torch.stack(remaining_ids)

        restore_ids = []
        for b in range(batch_size):
            combined_ids = torch.cat([remaining_ids[b], masked_ids[b]])
            restore_ids.append(torch.argsort(combined_ids))
        restore_ids = torch.stack(restore_ids)

        sequence_unmasked = torch.gather(sequence_flat, dim=1, index=remaining_ids.unsqueeze(-1).expand(-1, -1, sequence_flat.size(-1)))

        return sequence_unmasked, mask, restore_ids

    def forward_encoder(self, x, mask_ratio, signal_vectors, attn=None):
        # --------------------------------------------------------------------------
        # T1 pipeline
        # embed patches
        x = self.patch_embed(x)
        N, T, L, C = x.shape

        # add pos embed w/o cls token
        if self.sep_pos_embed:
            pos_embed = self.pos_embed_spatial.repeat(
                1, self.input_size[0], 1
            ) + torch.repeat_interleave(
                self.pos_embed_temporal,
                self.input_size[1] * self.input_size[2],
                dim=1,
            )
        else:
            pos_embed = self.pos_embed[:, :, :]
        x = x.view([N, T * L, C]) + pos_embed
        if self.mask_type == "st":
            x = x.reshape(N, T * L, C)
        elif self.mask_type == "t":
            x = x.reshape(N * T, L, C)
        elif self.mask_type == "tube":
            x = torch.einsum("ntlc->nltc", x.reshape([N, T, L, C])).reshape(
                [N, L, T * C]
            )
        else:
            raise NotImplementedError(f"not supported mask type {self.mask_type}")

        # masking: use affinity-guided masking for T1
        # reshape back to [N, T, L, C] to compute spatial affinity
        x_for_attn = x.view(N, T, L, C)
        spatial_reps = torch.mean(x_for_attn, dim=1)  # [N, L, C]
        attn_t1 = self.AffinityModel_T1(spatial_reps)

        # apply T1 affinity guided masking
        # x, mask_T1, ids_restore_T1 = self.random_masking_T1(x, mask_ratio)
        x, mask_T1, ids_restore_T1 = self.affinity_t1_guided_masking(x_for_attn, mask_ratio, attn_t1, 0.9, self.ratio_highest_attention)
        if self.mask_type in ["st", "t"]:
            x = x.view(N, -1, C)
        elif self.mask_type == "tube":
            _, L_new, _ = x.shape
            x = x.reshape([N, L_new, T, C])
            x = torch.einsum("nltc->ntlc", x)
            x = x.reshape([N, T * L_new, C])
            # N 1 L C -> N T L C
            mask = mask.repeat(1, T, 1, 1)
        else:
            raise NotImplementedError(f"not supported mask type {self.mask_type}")

        # append cls token
        # cls_token = self.cls_token + self.pos_embed[:, :1, :]
        # cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        # x = torch.cat((cls_tokens, x), dim=1)

        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        T1_data = self.norm(x)


        # --------------------------------------------------------------------------
        # fmri pipeline
        batch, num_voxels, num_timepoints_per_node = signal_vectors.shape
        num_patch_tokens = num_timepoints_per_node // self.num_time_points_seg

        reshaped_x = torch.reshape(
            signal_vectors, (batch, num_voxels, -1, self.num_time_points_seg)
        ).float()  # --> [batch, num_patch_tokens, num_voxels, timepoint_patching_size]

        # embedding
        fmri = self.linear1(reshaped_x)

        # position embed
        sf_pos_embed = self.sf_pos_embed.unsqueeze(2).repeat(1, 1, num_patch_tokens, 1)
        fmri = fmri + sf_pos_embed # spatial embedding

        temporal_embed = self.tf_pos_embed.unsqueeze(1).repeat(1, num_voxels, 1, 1)
        fmri = fmri + temporal_embed # temporal embedding

        # masking
        fmri, mask_fmri, ids_restore_fmri = self.FC_guided_masking(fmri, 0.2, attn, 0.5, self.ratio_highest_attention)
        # fmri, mask_fmri, ids_restore_fmri = self.random_masking_fmri(fmri, mask_ratio)
        mask_fmri = mask_fmri.view(batch, num_voxels, num_patch_tokens)

        fmri_data = self.sfl(fmri)

        return T1_data, mask_T1, ids_restore_T1, fmri_data, mask_fmri, ids_restore_fmri

    def forward_unified(self, T1_data, fmri_data):
        B, L_t1, D = T1_data.shape
        _, L_fmri, _ = fmri_data.shape

        x = torch.cat((T1_data, fmri_data), dim=1)

        for blk in self.uni_blocks:
            x = blk(x)
        x = self.uni_norm(x)

        T1_data = x[:, :L_t1, :]
        fmri_data = x[:, L_t1:, :] 
        
        assert T1_data.shape == (B, L_t1, D)
        assert fmri_data.shape == (B, L_fmri, D)

        return T1_data, fmri_data

    def forward_decoder(self, x, ids_restore, fmri_data, ids_restore_fmri):
        # --------------------------------------------------------------------------
        # T1 pipeline
        N = x.shape[0]
        T = self.patch_embed.t_grid_size
        H = W = self.patch_embed.grid_size

        # embed tokens
        x = self.decoder_embed(x)
        C = x.shape[-1]

        # append mask tokens to sequence
        mask_tokens = self.mask_token_t1.repeat(N, T * H * W + 0 - x.shape[1], 1)
        x_ = torch.cat([x[:, :, :], mask_tokens], dim=1)  # no cls token
        if self.mask_type == "st":
            x_ = x_.view([N, T * H * W, C])
        elif self.mask_type == "t":
            x_ = x_.view([N * T, H * W, C])
        elif self.mask_type == "tube":
            x_ = x_.reshape([N, T, H * W, C])
            x_ = torch.einsum("ntlc->nltc", x_)
            x_ = x_.reshape([N, H * W, T * C])
        else:
            raise NotImplementedError(f"not supported mask type {self.mask_type}")
        x_ = torch.gather(
            x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[2])
        )  # unshuffle
        if self.mask_type in ["st", "t"]:
            x = x_.view([N, T * H * W, C])
        elif self.mask_type == "tube":
            x = x_.reshape([N, H * W, T, C])
            x = torch.einsum("nltc->ntlc", x)
            x = x.reshape([N, T * H * W, C])
        else:
            raise NotImplementedError(f"not supported mask type {self.mask_type}")

        # x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token

        if self.sep_pos_embed:
            decoder_pos_embed = self.decoder_pos_embed_spatial.repeat(
                1, self.input_size[0], 1
            ) + torch.repeat_interleave(
                self.decoder_pos_embed_temporal,
                self.input_size[1] * self.input_size[2],
                dim=1,
            )
        else:
            decoder_pos_embed = self.decoder_pos_embed[:, :, :]

        # add pos embed
        x = x + decoder_pos_embed

        attn = self.decoder_blocks[0].attn
        requires_t_shape = hasattr(attn, "requires_t_shape") and attn.requires_t_shape
        if requires_t_shape:
            x = x.view([N, T, H * W, C])

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        if requires_t_shape:
            x = x.view([N, T * H * W, -1])

        # remove cls token
        x = x[:, :, :]

        # --------------------------------------------------------------------------
        # fmri pipeline
        # decoder
        df = self.linear3(fmri_data)

        batch_size, flatten_seq_len, hidden_dim = df.shape
        num_mask_tokens = ids_restore_fmri.shape[1] - flatten_seq_len

        # append mask tokens to sequence
        mask_tokens = self.mask_token_fmri.repeat(batch_size, num_mask_tokens, 1)
        x_fmri = torch.cat([df, mask_tokens], dim=1)  # no cls token
        x_fmri = torch.gather(
            x_fmri, dim=1, index=ids_restore_fmri.unsqueeze(-1).repeat(1, 1, hidden_dim)
        )  # unshuffle
        # --> x_ is shape torch.Size([batch_size, num_voxels, num_tokens, hidden_size])

        x_fmri = torch.reshape(
            x_fmri, shape=(batch_size, self.num_nodes, self.num_patch_tokens, hidden_dim)
        )  # --> [batch_size, num_voxels, unmasked_timepoints_per_voxel, hidden_size]

        df = x_fmri + self.decoder_tpos_embed.unsqueeze(1).repeat(1, self.num_nodes, 1, 1)
        df = df + self.decoder_spos_embed.unsqueeze(2).repeat(1, 1, self.num_patch_tokens, 1)

        # Flatten again
        df = torch.flatten(df, start_dim=1, end_dim=2)  # --> [batch, seq_len, dim]

        final_df = self.decoder(df)

        # predictor projection
        # recon_x = self.head(final_df)
        recon_fmri = self.decoder_pred1(final_df)
        recon_fmri = self.decoder_pred_nonlinearity(recon_fmri)
        recon_fmri = self.decoder_pred2(recon_fmri)


        recon_fmri = recon_fmri.view(batch_size, self.num_nodes, self.num_patch_tokens, self.num_time_points_seg)

        return x, recon_fmri

    def forward_loss(self, imgs, pred, mask, visualize):
        """
        imgs: [N, 3, T, H, W]
        pred: [N, t*h*w, u*p*p*3]
        mask: [N*t, h*w], 0 is keep, 1 is remove,
        返回:
            loss: 标量（只在被 mask 的 patch 上求均值）
            loss_roi: [L, 1] 每个 patch 的重建误差（仅在被 mask 的位置上对 batch 求均值），L 为 patch 数
        """
        target = self.patchify(imgs)
        if visualize:
            self.target = target
        if self.norm_pix_loss:
            self.mean = target.mean(dim=-1, keepdim=True)
            self.var = target.var(dim=-1, keepdim=True)
            target = (target - self.mean) / (self.var + 1.0e-6) ** 0.5

        # per-patch MSE
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch
        mask = mask.view(loss.shape)

        eps = 1e-7
        # 每个 patch 在 batch 上的平均重建误差（只计算被 mask 的位置）
        loss_per_patch = (loss * mask).sum(dim=0) / (mask.sum(dim=0) + eps)  # [L]
        loss_per_patch = loss_per_patch.unsqueeze(-1)  # [L, 1]

        # overall loss: mean over all removed patches across batch
        loss = (loss * mask).sum() / (mask.sum() + eps)  # mean loss on removed patches
        return loss, loss_per_patch

    def forward_loss_fmri(self, signal_values, pred_values, mask):
        batch, num_voxels, num_patch_tokens, num_time_points_seg = pred_values.shape
        signal_values = torch.reshape(signal_values, [batch, num_voxels, num_patch_tokens, num_time_points_seg]).float()
    
        assert signal_values.shape == pred_values.shape
        mask = mask.unsqueeze(-1).repeat(1, 1, 1, pred_values.shape[-1])

        mask = torch.flatten(mask, start_dim=2, end_dim=3)
        pred_values = torch.flatten(pred_values, start_dim=2, end_dim=3)
        signal_values = torch.flatten(signal_values, start_dim=2, end_dim=3)


        loss_roi = (
            ((pred_values - signal_values) ** 2) * mask
        ).sum(dim=(0)).sum(dim=(1)) / (mask.sum(dim=(0)).sum(dim=(1))+1e-7)  # MSE

        loss_rec = loss_roi.mean()

        '''
            x = self.gap(rep_mask.transpose(2, 1)).squeeze()
            y = self.gap(rep_mask_prediction.transpose(2, 1)).squeeze()

            x = x - x.mean(dim=0)
            y = y - y.mean(dim=0)

            std_x = torch.sqrt(x.var(dim=0) + 0.0001)
            std_y = torch.sqrt(y.var(dim=0) + 0.0001)
            std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2

            cov_x = (x.T @ x) / (len(targets) - 1)
            cov_y = (y.T @ y) / (len(targets) - 1)
            cov_loss = (off_diagonal(cov_x).pow_(2).sum().div(x.shape[-1])
                        + off_diagonal(cov_y).pow_(2).sum().div(x.shape[-1]))
            
            std_x = torch.sqrt(rep_mask.var(dim=0) + 0.0001)
            std_y = torch.sqrt(rep_mask_prediction.var(dim=0) + 0.0001)
            std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2

            # covariance loss
            x = rep_mask - rep_mask.mean(dim=0)
            y = rep_mask_prediction - rep_mask_prediction.mean(dim=0)

            cov_x = (x.transpose(1, 2) @ x) / (len(targets) - 1)
            cov_y = (y.transpose(1, 2) @ y) / (len(targets) - 1)
            cov_loss = (off_diagonal(cov_x).pow_(2).sum().div(x.shape[-1])
                        + off_diagonal(cov_y).pow_(2).sum().div(x.shape[-1]))
            
        '''
        y = self.gap(pred_values).squeeze()
        y = y - y.mean(dim=0)

        std_y = torch.sqrt(y.var(dim=0) + 0.0001)
        std_loss = torch.mean(F.relu(1 - std_y))

        cov_y = (y.T @ y) / (len(signal_values) - 1)
        cov_loss = off_diagonal(cov_y).pow_(2).sum().div(y.shape[-1])
        # total_loss = align_loss + std_loss + (0.04 * cov_loss)
        total_loss = loss_rec + std_loss + cov_loss


        return total_loss, loss_roi
    
    def forward_contrastive(self, T1_rep, fmri_rep, bidirect_contrast=False):
        # calculate nce loss for mean-visual representation and mean-audio representation

        T1_rep = torch.nn.functional.normalize(T1_rep, dim=-1)
        fmri_rep = torch.nn.functional.normalize(fmri_rep, dim=-1)

        total = torch.mm(T1_rep, torch.transpose(fmri_rep, 0, 1)) / 0.05

        # by default we use single directional
        if bidirect_contrast == False:
            nce = -torch.mean(torch.diag(torch.nn.functional.log_softmax(total, dim=0)))
            c_acc = torch.sum(torch.eq(torch.argmax(torch.nn.functional.softmax(total, dim=0), dim=0), torch.arange(0, total.shape[0], device=T1_rep.device))) / total.shape[0]
            return nce, c_acc
        else:
            nce_1 = -torch.mean(torch.diag(torch.nn.functional.log_softmax(total, dim=0)))
            nce_2 = -torch.mean(torch.diag(torch.nn.functional.log_softmax(total.t(), dim=0)))
            c_acc_1 = torch.sum(torch.eq(torch.argmax(torch.nn.functional.softmax(total, dim=0), dim=0), torch.arange(0, total.shape[0], device=T1_rep.device))) / total.shape[0]
            c_acc_2 = torch.sum(torch.eq(torch.argmax(torch.nn.functional.softmax(total.t(), dim=0), dim=0), torch.arange(0, total.shape[0], device=T1_rep.device))) / total.shape[0]
            nce = (nce_1 + nce_2) / 2
            c_acc = (c_acc_1 + c_acc_2) / 2
            return nce, c_acc

    def forward_cosine_similarity(self, T1_rep, fmri_rep):
        """
        Alignment loss between paired T1 and fmri representations only.
        不再使用 NCE/对比方式把不同样本推开；只拉近同一样本的特征。

        返回:
            loss: 标量张量，定义为 1 - mean(cosine_similarity)
            mean_cosine: 用于监控的平均余弦相似度
        """
        # normalize representations
        T1_norm = torch.nn.functional.normalize(T1_rep, dim=-1)
        fmri_norm = torch.nn.functional.normalize(fmri_rep, dim=-1)

        # per-sample cosine similarity (since normalized, dot product == cosine)
        cos_sim = torch.sum(T1_norm * fmri_norm, dim=-1)  # [batch]

        # alignment loss: 1 - mean cosine similarity
        loss = 1.0 - cos_sim.mean()

        mean_cosine = cos_sim.mean()

        return loss, mean_cosine

    def forward(self, signal_vectors, imgs, mask_ratio=0.75, visualize=False, knn_only=False, contrastive_weight=0.01, attn: Optional[bool] = None,):
        alpha = 1
        attn = (attn + alpha*self.AffinityModel(signal_vectors)) / 2

        imgs = imgs.permute(0, 2, 1, 3, 4)
        T1_data, mask_T1, ids_restore_T1, fmri_data, mask_fmri, ids_restore_fmri = self.forward_encoder(imgs, mask_ratio, signal_vectors, attn)
        
        # T1 data: [B, L_t1, D], fmri_data: [B, L_fmri, D]
        T1_data, fmri_data = self.forward_unified(T1_data, fmri_data)

        if knn_only:
            knn_latent = torch.mean(T1_data, dim=1, keepdim=False)
            knn_latent = torch.nn.functional.normalize(knn_latent, p=2, dim=1)
            return knn_latent

        pred_T1, pred_fmri = self.forward_decoder(T1_data, ids_restore_T1, fmri_data, ids_restore_fmri)  # [N, L, p*p*3]

        # MAE loss computation
        loss_T1, loss_t1_roi = self.forward_loss(imgs, pred_T1, mask_T1, visualize)
        loss_fmri, loss_fmri_roi = self.forward_loss_fmri(signal_vectors, pred_fmri, mask_fmri)
        loss_recon = loss_T1 + loss_fmri

        # contrastive loss computation
        if contrastive_weight != 0:
            # loss_c, c_acc = self.forward_contrastive(T1_data.mean(dim=1), fmri_data.mean(dim=1))
            loss_c, c_acc = self.forward_cosine_similarity(T1_data.mean(dim=1), fmri_data.mean(dim=1))
            loss_c = contrastive_weight * loss_c
        else:
            loss_c, c_acc = torch.tensor(0.0, device=imgs.device), torch.tensor(0.0, device=imgs.device)


        loss = loss_recon + loss_c

        if visualize:
            N, T, H, W, p, u, t, h, w = self.patch_info
            pred_T1 = pred_T1

            reconstruct = self.unpatchify(
                pred_T1 * mask_T1.reshape(N, t * h * w, 1) + self.target * (1 - mask_T1.reshape(N, t * h * w, 1))
            )
            masked = self.unpatchify(self.target * (1 - mask_T1.reshape(N, t * h * w, 1)))
            comparison = torch.stack(
                [imgs, masked, reconstruct],
                dim=1,
            )
            return loss, loss_T1, loss_fmri, loss_c, pred_T1, mask_T1, comparison, pred_fmri, mask_fmri
        else:
            return loss, loss_T1, loss_fmri, loss_c, pred_T1, mask_T1, torch.Tensor(), pred_fmri, mask_fmri


def mae_vit_base_patch16(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        # decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def mae_vit_large_patch16(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        # decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def mae_vit_huge_patch14(**kwargs):
    model = MaskedAutoencoderViT(
        patch_size=14,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        # decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

# set recommended archs
# mae_vit_base_patch16 = mae_vit_base_patch16_dec512d8b  # decoder: 512 dim, 8 blocks
# mae_vit_large_patch16 = mae_vit_large_patch16_dec512d8b  # decoder: 512 dim, 8 blocks
# mae_vit_huge_patch14 = mae_vit_huge_patch14_dec512d8b  # decoder: 512 dim, 8 blocks