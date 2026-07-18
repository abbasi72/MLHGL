import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
#import tensorflow as tf
class HyGAN(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Feature transformation layers
        self.W_node = nn.Linear(in_dim, hidden_dim)
        self.W_hyperedge = nn.Linear(in_dim, hidden_dim)
        
        # Attention layers
        self.attention_node = nn.Linear(hidden_dim, hidden_dim)
        self.attention_hyperedge = nn.Linear(hidden_dim, hidden_dim)
        
        # Output layer and normalization
        self.output_layer = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, hyperedge_index):
        """
        x: node features (shape: num_nodes × in_dim)
        hyperedge_index: hyperedge connections (shape: 2 × num_edges)
                       hyperedge_index[0]: hyperedge indices
                       hyperedge_index[1]: node indices belonging to hyperedges
        """
        # Convert inputs to tensors if they are numpy arrays
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        hyperedges={}
        for i in range (len(hyperedge_index)):
            hyperedges[i]= torch.tensor(hyperedge_index[i])
        hyperedge_index = hyperedges#tf.convert_to_tensor(hyperedges)
      
        # Node feature transformation
        h_nodes = F.relu(self.W_node(x))
        print(f"h_nodes shape: {h_nodes.shape}")
        
        # 1. Create initial hyperedge embeddings (mean of member nodes)
        # Check if indices are within bounds
        if torch.max(hyperedge_index[1]) >= x.shape[0]:
            raise ValueError(f"Node index {torch.max(hyperedge_index[1])} out of bounds for x with shape {x.shape}")
        #for i in range(len(hyperedge_index)):
        h_hyperedges = scatter_mean(
            h_nodes[hyperedge_index[0]], 
            hyperedge_index[0], 
            dim=0)#,dim_size=torch.max(hyperedge_index[0]).item() + 1 if hyperedge_index.numel() > 0 else 0)
        print(f"h_hyperedges shape: {h_hyperedges.shape}")
        
        # 2. Node-to-Hyperedge Attention
        query_nodes = self.attention_node(h_nodes)
        key_hyperedges = self.attention_hyperedge(h_hyperedges)
        
        # Attention scores
        attention_scores = torch.matmul(query_nodes, key_hyperedges.T) / torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float32))
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Update hyperedge embeddings
        h_hyperedges_updated = torch.matmul(attention_weights, h_hyperedges)
        
        # 3. Hyperedge-to-Node Attention
        query_hyperedges = self.attention_hyperedge(h_hyperedges_updated)
        key_nodes = self.attention_node(h_nodes)
        
        attention_scores = torch.matmul(query_hyperedges, key_nodes.T) / torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float32))
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Update node embeddings
        h_nodes_updated = torch.matmul(attention_weights.T, h_hyperedges_updated)
        
        # Residual connection and layer normalization
        h_nodes_updated = self.layer_norm(h_nodes + h_nodes_updated)
        h_nodes_updated = F.relu(self.output_layer(h_nodes_updated))
        
        return h_nodes_updated