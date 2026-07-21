"""AUFE heads (paper 034 Q4 proposal, claims-ledger C-005).

Three small train+inference components attached to the extrapolated border
tokens z_i produced by UNIC's pretext_neck (the running-code "FEM"):

  H_aes : z_i -> a_i in R^aes_dim   (1 linear layer)   -- aesthetic descriptor
  H_unc : z_i -> s_i in R           (1 linear layer)   -- log-variance / uncertainty
  gate  : z~_i = z_i * sigmoid(alpha * (-s_i) + beta)  -- [design - can thuc nghiem]
  fuse  : u_i = Linear([z~_i ; a_i]) -> R^d            -- [design - can thuc nghiem]

Notes kept honest:
- The pipeline note writes the fuse as Conv1x1. On a token sequence
  [n_tokens, batch, d] a 1x1 convolution over channels is mathematically the
  same linear map applied per token, so we implement it as nn.Linear.
- Identity initialisation: at step 0 the module is (numerically) a no-op so
  every ablation run starts from exactly the baseline behaviour:
    * H_unc weight+bias = 0            -> s_i = 0
    * gate beta init = 4.0             -> gate = sigmoid(4) ~ 0.982 ~ 1
    * fuse weight = [I_d | 0], bias 0  -> u_i = z~_i ~ z_i
- enable_aes / enable_unc are ablation switches (R0..R4 of the plan). With
  both off, forward returns u_i = z_i exactly and the model is the baseline.
"""
import torch
import torch.nn as nn


class AUFEHeads(nn.Module):
    def __init__(self, d_model: int = 256, aes_dim: int = 32,
                 enable_aes: bool = True, enable_unc: bool = True,
                 gate_beta_init: float = 4.0):
        super().__init__()
        self.d_model = d_model
        self.aes_dim = aes_dim
        self.enable_aes = enable_aes
        self.enable_unc = enable_unc

        self.h_aes = nn.Linear(d_model, aes_dim)
        self.h_unc = nn.Linear(d_model, 1)
        self.gate_alpha = nn.Parameter(torch.tensor(1.0))
        self.gate_beta = nn.Parameter(torch.tensor(float(gate_beta_init)))
        self.fuse = nn.Linear(d_model + aes_dim, d_model)

        self._identity_init()

    def _identity_init(self):
        # H_unc starts at exactly s_i = 0 so exp(-s)=1 and the AU loss
        # coincides with the plain residual at step 0 (sanity check of the plan).
        nn.init.zeros_(self.h_unc.weight)
        nn.init.zeros_(self.h_unc.bias)
        # H_aes: small random init (its output only feeds the aes loss and the
        # zero half of fuse, so it cannot perturb the baseline at step 0).
        nn.init.xavier_uniform_(self.h_aes.weight)
        nn.init.zeros_(self.h_aes.bias)
        # fuse = [I_d | 0] so u_i = z~_i at step 0.
        with torch.no_grad():
            self.fuse.weight.zero_()
            self.fuse.weight[:, : self.d_model] = torch.eye(self.d_model)
            self.fuse.bias.zero_()

    def forward(self, z: torch.Tensor):
        """z: [n_tokens, batch, d_model] (same layout as pretext_neck output).

        Returns (u, a, s):
          u: [n_tokens, batch, d_model] decoder input tokens
          a: [n_tokens, batch, aes_dim]  (zeros when enable_aes=False)
          s: [n_tokens, batch, 1]        (zeros when enable_unc=False)
        """
        n, b, _ = z.shape
        if self.enable_aes:
            a = self.h_aes(z)
        else:
            a = z.new_zeros((n, b, self.aes_dim))

        if self.enable_unc:
            s = self.h_unc(z)
            gate = torch.sigmoid(self.gate_alpha * (-s) + self.gate_beta)
            z_tilde = z * gate
        else:
            s = z.new_zeros((n, b, 1))
            z_tilde = z

        if self.enable_aes or self.enable_unc:
            u = self.fuse(torch.cat([z_tilde, a], dim=-1))
        else:
            # Full baseline mode (R0): heads bypassed entirely.
            u = z
        return u, a, s
