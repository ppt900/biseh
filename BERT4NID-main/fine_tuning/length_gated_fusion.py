import torch
from torch import nn


class LengthGatedFusion(nn.Module):
    """Use byte-conditioned packet gates to modulate the byte CLS channels."""

    MAX_SCALE_CHANGE = 0.1

    def __init__(self, hidden_size, gate_size=64):
        super().__init__()
        self.byte_projection = nn.Linear(hidden_size, gate_size, bias=False)
        self.packet_projection = nn.Linear(hidden_size, gate_size)
        self.gate_score = nn.Linear(gate_size, 1)
        self.scale_projection = nn.Sequential(
            nn.Linear(hidden_size, gate_size, bias=False),
            nn.GELU(),
            nn.Linear(gate_size, hidden_size, bias=False),
        )
        self.init_identity()

    def init_identity(self):
        nn.init.zeros_(self.scale_projection[-1].weight)

    def forward(self, byte_cls, length_hidden, packet_mask):
        """Fuse [batch, hidden] and [batch, tokens, hidden] into [batch, hidden]."""
        valid_packets = packet_mask.unsqueeze(-1)
        packet_features = length_hidden.masked_fill(~valid_packets, 0)
        byte_context = self.byte_projection(byte_cls).unsqueeze(1)
        packet_context = self.packet_projection(packet_features)
        packet_gates = self.gate_score(torch.tanh(byte_context + packet_context)).sigmoid()

        # Divide by packet count so uniformly weak gates can suppress the whole summary.
        packet_count = valid_packets.sum(dim=1).clamp_min(1)
        length_summary = (packet_gates * packet_features).sum(dim=1) / packet_count

        # The bias-free projection maps an empty packet summary to an identity scale.
        scale_delta = self.MAX_SCALE_CHANGE * self.scale_projection(length_summary).tanh()
        return byte_cls * (1 + scale_delta)
