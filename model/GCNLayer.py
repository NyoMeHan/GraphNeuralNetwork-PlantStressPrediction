import torch
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')


class GCNLayer(nn.Module):


    def __init__(self, in_features, out_features, use_bias=True, dropout=0.1):
        super(GCNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Learnable weight matrix
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))

        # Optional bias
        if use_bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Layer normalization for stability
        self.layer_norm = nn.LayerNorm(out_features)

        self.reset_parameters()

    def reset_parameters(self):

        nn.init.xavier_uniform_(self.weight, gain=1.414)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj, use_self_loop=True, self_loop_weight=1.0):

        # Add self-loops
        if use_self_loop:
            identity = torch.eye(adj.size(0), device=adj.device)
            adj_with_self_loops = adj + (identity * self_loop_weight)
        else:
            adj_with_self_loops = adj

        # Symmetric normalization
        # This ensures nodes with many neighbors don't dominate
        # and nodes with few neighbors aren't overwhelmed

        # Calculate degree (sum of edge weights for each node)
        degree = torch.sum(adj_with_self_loops, dim=1)

        # Prevent division by zero for isolated nodes
        degree = torch.clamp(degree, min=1e-6)

        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0

        # Create diagonal matrix
        degree_matrix = torch.diag(degree_inv_sqrt)

        # Normalized adjacency
        adj_normalized = torch.mm(
            torch.mm(degree_matrix, adj_with_self_loops),
            degree_matrix
        )

        # Feature transformation
        # Transform input features: X * W, (batch, n_nodes, out_features)
        support = torch.matmul(x, self.weight)

        # Apply dropout to features
        support = self.dropout(support)

        # Graph convolution (message passing)
        # Aggregate features from self and neighbors: A_norm * (X * W)
        # Each node combines its own features (via self-loop) and neighbor features (via edges)
        out = torch.matmul(adj_normalized, support)  # (batch, n_nodes, out_features)

        # Add bias and normalize

        if self.bias is not None:
            out = out + self.bias

        # Layer normalization for training stability
        out = self.layer_norm(out)

        return out

    def extra_repr(self):

        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'


class EnhancedGCNLayer(nn.Module):

    def __init__(self, in_features, out_features, use_bias=True, dropout=0.1):
        super(EnhancedGCNLayer, self).__init__()

        self.gcn = GCNLayer(in_features, out_features, use_bias, dropout)

        # Attention weights for neighbor importance
        self.attention = nn.Linear(out_features, 1)

    def forward(self, x, adj):

        # Standard GCN
        gcn_out = self.gcn(x, adj)

        # Calculate attention scores
        attention_scores = torch.sigmoid(self.attention(gcn_out))

        # Weight output by attention
        out = gcn_out * attention_scores

        return out