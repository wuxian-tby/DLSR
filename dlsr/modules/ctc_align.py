import torch
import torch.nn as nn


class CTCAlign(nn.Module):
    """MVCL-DAF-style soft CTC alignment to a fixed target sequence length."""

    def __init__(self, input_dim, output_length):
        super().__init__()
        self.output_length = output_length
        self.position_predictor = nn.LSTM(
            input_size=input_dim,
            hidden_size=output_length + 1,
            num_layers=2,
            batch_first=True,
        )

    def forward(self, x):
        if x.size(1) == self.output_length:
            return x
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        position_logits, _ = self.position_predictor(x)
        position_probs = torch.softmax(position_logits, dim=-1)[..., 1:]
        alignment = position_probs.transpose(1, 2)
        aligned = torch.bmm(alignment, x)
        return torch.nan_to_num(aligned, nan=0.0, posinf=0.0, neginf=0.0)
