from model.GCNLayer import *
import warnings
warnings.filterwarnings('ignore')


class TGCN(nn.Module):


    def __init__(self, n_nodes, n_features, gcn_hidden, gru_hidden, n_classes, dropout=0.15):
        super(TGCN, self).__init__()

        self.n_nodes = n_nodes
        self.n_features = n_features
        self.gcn_hidden = gcn_hidden
        self.gru_hidden = gru_hidden
        self.n_classes = n_classes


        # SPATIAL COMPONENT: Graph Convolutional Layers
        # Aggregate information from self (via self-loops) and neighbors (via graph edges)
        self.gcn1 = GCNLayer(n_features, gcn_hidden, use_bias=True, dropout=dropout)
        self.gcn2 = GCNLayer(gcn_hidden, gcn_hidden, use_bias=True, dropout=dropout)

        # Batch normalization for stability
        self.bn1 = nn.BatchNorm1d(n_nodes)
        self.bn2 = nn.BatchNorm1d(n_nodes)


        # TEMPORAL COMPONENT: GRU for sequence modeling
        # Learns how plant health evolves over time
        self.gru = nn.GRU(
            input_size=gcn_hidden,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            dropout=0  # Single layer, no internal dropout
        )


        # PER-NODE CLASSIFICATION
        # Each plant gets its own prediction
        self.fc1 = nn.Linear(gru_hidden, 64)
        self.fc2 = nn.Linear(64, n_classes)

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        # Initialize weights
        self._initialize_weights()

        print(f"\n T-GCN Architecture:")
        print(f"  Spatial: GCN ({n_features} => {gcn_hidden} → {gcn_hidden})")
        print(f"  Temporal: GRU ({gcn_hidden} => {gru_hidden})")
        print(f"  Classifier: FC ({gru_hidden} => 64 → {n_classes})")
        print(f"  Per-node predictions: {n_nodes} plants")
        print(f"  Self-loops: Enabled")
        print(f"  Neighbor aggregation: Enabled")

    def _initialize_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, adj):

        batch_size, seq_len, n_nodes, n_features = x.size()

        # SPATIAL PROCESSING: Process each timestep through GCN
        # At each timestep, plants exchange information via graph
        gcn_outputs = []

        for t in range(seq_len):
            # Get features at timestep t
            x_t = x[:, t, :, :]  # (batch, n_nodes, n_features)


            # GCN Layer 1: Initial feature extraction
            # Each plant aggregates from its own sensors (self-loop) and neighbor plant sensors (edges)
            h = self.gcn1(x_t, adj, use_self_loop=True, self_loop_weight=1.0)
            h = self.bn1(h)
            h = self.relu(h)
            h = self.dropout(h)


            # GCN Layer 2: Higher-level feature learning
            # Aggregate refined features from self and neighbors
            h = self.gcn2(h, adj, use_self_loop=True, self_loop_weight=1.0)
            h = self.bn2(h)
            h = self.relu(h)
            h = self.dropout(h)

            gcn_outputs.append(h)

        # Stack GCN outputs: (batch, seq_len, n_nodes, gcn_hidden)
        gcn_outputs = torch.stack(gcn_outputs, dim=1)


        # TEMPORAL PROCESSING: Apply GRU to each node
        # Each plant learns temporal patterns in its own data
        gru_outputs = []

        for node in range(n_nodes):
            # Get temporal sequence for this plant
            # (batch, seq_len, gcn_hidden)
            node_sequence = gcn_outputs[:, :, node, :]

            # Process sequence through GRU
            gru_out, _ = self.gru(node_sequence)

            # Take last timestep output (final state)
            # (batch, gru_hidden)
            final_state = gru_out[:, -1, :]

            gru_outputs.append(final_state)

        # Stack outputs: (batch, n_nodes, gru_hidden)
        temporal_features = torch.stack(gru_outputs, dim=1)


        # PER-NODE CLASSIFICATION
        # Each plant gets individual prediction

        # First layer
        out = self.fc1(temporal_features)  # (batch, n_nodes, 64)
        out = self.relu(out)
        out = self.dropout(out)

        # Output layer
        out = self.fc2(out)  # (batch, n_nodes, n_classes)

        return out

    def predict_single_plant(self, x, adj, plant_idx):

        self.eval()
        with torch.no_grad():
            out = self.forward(x, adj)
            plant_pred = out[:, plant_idx, :]  # (batch, n_classes)
            probs = torch.softmax(plant_pred, dim=-1)
        return probs

    def get_node_embeddings(self, x, adj):

        self.eval()
        with torch.no_grad():
            batch_size, seq_len, n_nodes, n_features = x.size()

            # Process through GCN
            gcn_outputs = []
            for t in range(seq_len):
                x_t = x[:, t, :, :]
                h = self.gcn1(x_t, adj, use_self_loop=True)
                h = self.bn1(h)
                h = self.relu(h)
                h = self.gcn2(h, adj, use_self_loop=True)
                h = self.bn2(h)
                h = self.relu(h)
                gcn_outputs.append(h)

            gcn_outputs = torch.stack(gcn_outputs, dim=1)

            # Process through GRU for each node
            embeddings = []
            for node in range(n_nodes):
                node_sequence = gcn_outputs[:, :, node, :]
                gru_out, _ = self.gru(node_sequence)
                embeddings.append(gru_out[:, -1, :])

            embeddings = torch.stack(embeddings, dim=1)

        return embeddings


class TGCNWithAttention(nn.Module):

    def __init__(self, n_nodes, n_features, gcn_hidden, gru_hidden, n_classes, dropout=0.15):
        super(TGCNWithAttention, self).__init__()

        # Base T-GCN
        self.tgcn = TGCN(n_nodes, n_features, gcn_hidden, gru_hidden, n_classes, dropout)

        # Attention mechanism for neighbor importance
        self.attention = nn.Sequential(
            nn.Linear(gru_hidden, gru_hidden // 2),
            nn.Tanh(),
            nn.Linear(gru_hidden // 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x, adj):

        # Get base TGCN output
        base_out = self.tgcn(x, adj)

        # Get embeddings for attention
        embeddings = self.tgcn.get_node_embeddings(x, adj)

        # Calculate attention weights
        attention_weights = self.attention(embeddings)

        # Apply attention to predictions
        out = base_out * attention_weights

        return out
