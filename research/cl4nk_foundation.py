"""Experimental AWAKEN residual architecture. Not a deployed model."""
import torch
from torch import nn

class CL4NKFoundation(nn.Module):
    """Identity-initialized, trainable nonlinear residual before the LM head."""
    def __init__(self, width, rank=32):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return hidden + self.up(torch.nn.functional.silu(self.down(self.norm(hidden))))

class FoundationHead(nn.Module):
    def __init__(self, original_head, width, rank=32):
        super().__init__()
        self.foundation = CL4NKFoundation(width, rank)
        self.original_head = original_head

    def forward(self, hidden):
        return self.original_head(self.foundation(hidden))

def attach(model, rank=32):
    head = model.get_output_embeddings()
    for p in model.parameters():
        p.requires_grad_(False)
    wrapper = FoundationHead(head, model.config.hidden_size, rank)
    wrapper.foundation.to(device=head.weight.device, dtype=head.weight.dtype)
    model.set_output_embeddings(wrapper)
    return wrapper.foundation

if __name__ == "__main__":
    torch.manual_seed(42)
    block = CL4NKFoundation(64, 8)
    x = torch.randn(2, 5, 64)
    assert torch.equal(block(x), x)
    opt = torch.optim.AdamW(block.parameters(), lr=0.003)
    target = x + 0.1 * torch.tanh(x)
    before = (block(x)-target).square().mean().item()
    for _ in range(100):
        opt.zero_grad()
        loss = (block(x)-target).square().mean()
        loss.backward()
        opt.step()
    after = (block(x)-target).square().mean().item()
    assert after < before
    print({"synthetic_loss_before": before, "synthetic_loss_after": after, "parameters": sum(p.numel() for p in block.parameters())})
