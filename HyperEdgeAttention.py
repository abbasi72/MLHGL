class HyperEdgeAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.attention = nn.Linear(hidden_dim, 1)
    
    def forward(self, z_views):
        # z_views: لیست امبدینگ‌های هر هایپرگراف (شکل: [num_drugs, hidden_dim] × 3)
        weights = torch.softmax(self.attention(self.W(torch.stack(z_views, dim=1))), dim=1)
        return (weights * torch.stack(z_views, dim=1)).sum(dim=1)