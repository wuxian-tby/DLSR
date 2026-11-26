import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMModule(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers=1,
        batch_first=True,
        dropout_rate=0.5,
    ):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=batch_first,
            bidirectional=True,
        )
        self.dropout_output = nn.Dropout(dropout_rate)

    def forward(self, x):
        output, _ = self.bilstm(x)
        return self.dropout_output(output)


class DynamicLayer(nn.Module):
    """Dynamic fully connected layer used by the original MVCL-DAF."""

    def __init__(self, input_dim, output_dim, max_depth):
        super().__init__()
        self.max_depth = max_depth
        self.layers = nn.ModuleList(
            [
                nn.Linear(input_dim if depth == 0 else output_dim, output_dim)
                for depth in range(max_depth)
            ]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(output_dim, 1) for _ in range(max_depth)]
        )

    def forward(self, x, depth=0):
        if depth >= self.max_depth:
            return x
        x = F.relu(self.layers[depth](x))
        gate_status = torch.sigmoid(self.gates[depth](x)).mean()
        if gate_status > 0.5:
            return self.forward(x, depth + 1)
        return x


class GGuidedDAF(nn.Module):
    """Original DAF structure with G replacing the text anchor.

    Language is added as a third auxiliary branch parallel to the original
    visual and acoustic branches.
    """

    def __init__(self, dim, max_depth=3, dropout=0.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"GGuidedDAF requires an even feature dim, got {dim}")

        pair_dim = dim * 2
        self.text_dyn = DynamicLayer(pair_dim, dim, max_depth=max_depth)
        self.visual_dyn = DynamicLayer(pair_dim, dim, max_depth=max_depth)
        self.acoustic_dyn = DynamicLayer(pair_dim, dim, max_depth=max_depth)

        self.text_reshape = nn.Linear(dim, dim)
        self.visual_reshape = nn.Linear(dim, dim)
        self.acoustic_reshape = nn.Linear(dim, dim)

        self.attn_l = nn.Sequential(
            BiLSTMModule(dim, dim // 2, num_layers=1, dropout_rate=0.5),
            nn.Linear(dim, 1),
        )
        self.attn_v = nn.Sequential(
            BiLSTMModule(dim, dim // 2, num_layers=1, dropout_rate=0.5),
            nn.Linear(dim, 1),
        )
        self.attn_a = nn.Sequential(
            BiLSTMModule(dim, dim // 2, num_layers=1, dropout_rate=0.5),
            nn.Linear(dim, 1),
        )

        self.prelu_weight_l = nn.Parameter(torch.tensor(0.25))
        self.prelu_weight_v = nn.Parameter(torch.tensor(0.25))
        self.prelu_weight_a = nn.Parameter(torch.tensor(0.25))

        self.layer_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _weighted_aux(anchor, auxiliary, dynamic, reshape, attention, prelu_weight):
        pair = torch.cat((auxiliary, anchor), dim=-1)
        weight = F.prelu(dynamic(pair), prelu_weight)
        weighted_auxiliary = weight * reshape(auxiliary)
        score = torch.sigmoid(attention(weighted_auxiliary))
        return weighted_auxiliary, score

    def forward(self, z_g, z_l, z_a, z_v, active_modalities=None):
        expected_shape = z_g.shape
        for name, tensor in (("z_l", z_l), ("z_a", z_a), ("z_v", z_v)):
            if tensor.shape != expected_shape:
                raise ValueError(
                    f"{name} must match z_g shape {tuple(expected_shape)}, "
                    f"got {tuple(tensor.shape)}"
                )
        if active_modalities is None:
            active_modalities = (True, True, True)
        active_l, active_a, active_v = active_modalities

        weighted_l, score_l = self._weighted_aux(
            z_g,
            z_l,
            self.text_dyn,
            self.text_reshape,
            self.attn_l,
            self.prelu_weight_l,
        )
        weighted_v, score_v = self._weighted_aux(
            z_g,
            z_v,
            self.visual_dyn,
            self.visual_reshape,
            self.attn_v,
            self.prelu_weight_v,
        )
        weighted_a, score_a = self._weighted_aux(
            z_g,
            z_a,
            self.acoustic_dyn,
            self.acoustic_reshape,
            self.attn_a,
            self.prelu_weight_a,
        )
        if not active_l:
            weighted_l = torch.zeros_like(weighted_l)
            score_l = torch.zeros_like(score_l)
        if not active_v:
            weighted_v = torch.zeros_like(weighted_v)
            score_v = torch.zeros_like(score_v)
        if not active_a:
            weighted_a = torch.zeros_like(weighted_a)
            score_a = torch.zeros_like(score_a)

        total_score = score_l + score_v + score_a + 1e-6
        alpha_l = score_l / total_score
        alpha_v = score_v / total_score
        alpha_a = score_a / total_score
        self.last_weight_distribution = {
            "text": alpha_l.detach(),
            "acoustic": alpha_a.detach(),
            "visual": alpha_v.detach(),
        }

        fusion = (
            z_g
            + alpha_l * weighted_l
            + alpha_v * weighted_v
            + alpha_a * weighted_a
        )
        return self.dropout(self.layer_norm(fusion))
