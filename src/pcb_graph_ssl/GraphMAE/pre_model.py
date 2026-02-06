

from typing import Optional
from functools import partial
from itertools import chain


import torch
import torch.nn as nn



from pcb_graph_ssl.GraphMAE.utilits import drop_edge, sce_loss
from pcb_graph_ssl.GraphMAE.models import SimpleGIN

class PreModel(nn.Module):
    def __init__(
            self,
            in_dim: int,
            num_hidden: int,
            num_layers: int,
            # nhead: int,
            # nhead_out: int,
            # activation: str,
            feat_drop: float,
            # attn_drop: float,
            # negative_slope: float,
            # residual: bool,
            # norm: Optional[str],
            mask_rate: float = 0.3,
            # encoder_type: str = "gat",
            decoder_type: str = "gin",
            loss_fn: str = "sce",
            drop_edge_rate: float = 0.0,
            replace_rate: float = 0.1,
            alpha_l: float = 2,
            # concat_hidden: bool = False,
         ):
        super(PreModel, self).__init__()
        self._mask_rate = mask_rate

        self._decoder_type = decoder_type
        self._drop_edge_rate = drop_edge_rate
        self._output_hidden_size = num_hidden
        # self._concat_hidden = concat_hidden
        
        self._replace_rate = replace_rate
        self._mask_token_rate = 1 - self._replace_rate


        enc_num_hidden = num_hidden

        # build encoder
        self.encoder = SimpleGIN(
            in_channels=in_dim,
            hidden_channels=enc_num_hidden,
            num_layers=num_layers,
            num_classes=5,
            train_eps=True,
            drop_prob=feat_drop
            )

        dec_in_dim = sum(self.encoder.hidden_channels)
        dec_num_hidden = num_hidden 

        # build decoder for attribute prediction
        self.decoder = SimpleGIN(
            in_channels=dec_in_dim,
            hidden_channels=dec_num_hidden,
            num_layers=1,
            num_classes=5,
            train_eps=True,
            drop_prob=feat_drop,
            last_mlp_layer=True,
            last_dim=in_dim
        )

        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim))
        self.encoder_to_decoder = nn.Linear(dec_in_dim, dec_in_dim, bias=False)

        # * setup loss function
        self.criterion = self.setup_loss_fn(loss_fn, alpha_l)

    @property
    def output_hidden_dim(self):
        return self._output_hidden_size

    def setup_loss_fn(self, loss_fn, alpha_l):
        if loss_fn == "mse":
            criterion = nn.MSELoss()
        elif loss_fn == "sce":
            criterion = partial(sce_loss, alpha=alpha_l)
        else:
            raise NotImplementedError
        return criterion
    
    def encoding_mask_noise(self, g, x, mask_rate=0.3):
        num_nodes = g.num_nodes
        perm = torch.randperm(num_nodes, device=x.device)
        num_mask_nodes = int(mask_rate * num_nodes)

        # random masking
        mask_nodes = perm[: num_mask_nodes]
        keep_nodes = perm[num_mask_nodes: ]

        out_x = g.x.clone()
        if self._replace_rate > 0:
            num_noise_nodes = int(self._replace_rate * num_mask_nodes)
            perm_mask = torch.randperm(num_mask_nodes, device=x.device)
            
            # Identify which masked nodes become [MASK] tokens and which become random noise
            token_nodes = mask_nodes[perm_mask[: int(self._mask_token_rate * num_mask_nodes)]]
            noise_nodes = mask_nodes[perm_mask[-int(self._replace_rate * num_mask_nodes):]]
            
            # Pick random features from other nodes to use as noise
            noise_to_be_chosen = torch.randperm(num_nodes, device=x.device)[:num_noise_nodes]

            
            out_x[token_nodes] = 0.0
            out_x[noise_nodes] = g.x[noise_to_be_chosen]
        else:
            token_nodes = mask_nodes
            out_x[mask_nodes] = 0.0

        out_x[token_nodes] += self.enc_mask_token

        use_g = g.clone()
        use_g.x = out_x
            # print(f"Masking len {len(mask_nodes)} nodes ({mask_rate*100:.1f}%) with {len(token_nodes)} [MASK] tokens and {len(noise_nodes)} random noise nodes.")
            # print(f' output graph of encoding mask noise {use_g}')

        return use_g, out_x, (mask_nodes, keep_nodes)

    def forward(self, g):
        # ---- attribute reconstruction ----
        loss = self.mask_attr_prediction(g, g.x)
        return loss
    
    def mask_attr_prediction(self, g, x):
        # print(f'Input graph in forward: {g}')
        pre_use_g, use_x, (mask_nodes, keep_nodes) = self.encoding_mask_noise(g, x, self._mask_rate)

        if self._drop_edge_rate > 0:
            use_g, masked_edges = drop_edge(pre_use_g, self._drop_edge_rate, return_edges=True)
        else:
            use_g = pre_use_g
        # print(f'Graph after edge dropping:input to encoder  most probably same as output encoding mask noise {use_g}')
        enc_rep = self.encoder(use_g)
        # print(f'Encoder representation shape: out put from encoder input to encoder_to_decoder enc_rep.shape {enc_rep.shape}')
        # if self._concat_hidden:
        #     enc_rep = torch.cat(all_hidden, dim=1)

        # ---- attribute reconstruction ----
        rep = self.encoder_to_decoder(enc_rep)
        # print(f'output of encoder to decoder rep.shape {rep.shape}')

        if self._decoder_type not in ("mlp", "linear"):
            # * remask, re-mask
            rep[mask_nodes] = 0
            pre_use_g.x = rep

        if self._decoder_type in ("mlp", "linear") :
            recon = self.decoder(rep)
        else:
            recon = self.decoder(pre_use_g) 

        x_init = g.x[mask_nodes]
        x_rec = recon[mask_nodes]

        loss = self.criterion(x_rec, x_init)
        return loss

    def embed(self, g, x):
        rep = self.encoder(g)
        return rep

    @property
    def enc_params(self):
        return self.encoder.parameters()
    
    @property
    def dec_params(self):
        return chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])

