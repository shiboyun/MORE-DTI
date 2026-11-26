import torch
import torch.nn as nn
import torch.nn.functional as F


def swiglu(x, dim):
    x = torch.chunk(x, 2, dim=dim)
    return F.silu(x[0]) * x[1]

class SmilesEncoder(nn.Module):
    """smiles feature extraction."""

    def __init__(self, args, vocab_size, hid_dim, n_layers, kernel_size, dropout):
        super().__init__()

        assert kernel_size % 2 == 1, "Kernel size must be odd (for now)"

        self.hid_dim = hid_dim
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.n_layers = n_layers

        self.embedding = nn.Embedding(vocab_size, self.hid_dim, padding_idx=0)
        self.scale = torch.sqrt(torch.FloatTensor([0.5])).to(args.device)
        self.convs = nn.ModuleList(
            [nn.Conv1d(self.hid_dim, 2 * self.hid_dim, kernel_size, padding=(kernel_size - 1) // 2) for _ in
             range(self.n_layers)])
        self.bns = nn.ModuleList(
            [nn.BatchNorm1d(2 * self.hid_dim) for _ in range(self.n_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.hid_dim, self.hid_dim)

    def forward(self, smiles):
        conv_input = self.embedding(smiles)
        conv_input = conv_input.permute(0, 2, 1)
        for i, conv in enumerate(self.convs):
            conved = conv(self.dropout(conv_input))
            conved = self.bns[i](conved)

            conved = F.glu(conved, dim=1)

            conved = (conved + conv_input) * self.scale

            conv_input = conved

        conved = conved.permute(0, 2, 1)
        conved = self.fc(conved)
        return conved