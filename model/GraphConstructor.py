import numpy as np
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')


class GraphConstructor:

    def __init__(self, n_nodes, method='correlation', top_k=4, min_similarity=0.1):

        self.n_nodes = n_nodes
        self.method = method
        self.top_k = top_k
        self.min_similarity = min_similarity

        print(f"\nGraph Constructor Configuration:")
        print(f"  Nodes: {n_nodes}")
        print(f"  Method: {method}")
        print(f"  Top-K neighbors: {top_k}")
        print(f"  Min similarity threshold: {min_similarity}")

    def build_adjacency_matrix(self, features):

        # Calculate similarity matrix

        if self.method == 'correlation':
            similarity_matrix = np.abs(np.corrcoef(features))

            # Handle NaN values
            similarity_matrix = np.nan_to_num(similarity_matrix, nan=0.0)

        elif self.method == 'euclidean':
            # Euclidean distance converted to similarity
            distances = squareform(pdist(features, metric='euclidean'))
            # Convert to similarity: closer = more similar
            similarity_matrix = 1 / (1 + distances)

        elif self.method == 'cosine':
            # Cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            similarity_matrix = cosine_similarity(features)
            # Take absolute value
            similarity_matrix = np.abs(similarity_matrix)

        else:
            raise ValueError(f"Unknown similarity method: {self.method}")

        # Filter noise
        # Remove weak connections
        similarity_matrix_filtered = similarity_matrix.copy()
        similarity_matrix_filtered[similarity_matrix_filtered < self.min_similarity] = 0

        # Set diagonal to 0 temporarily (will add self-loops later)
        np.fill_diagonal(similarity_matrix_filtered, 0)

        print(f"\nSimilarity Statistics:")
        print(f"  Min similarity: {similarity_matrix[similarity_matrix > 0].min():.3f}")
        print(f"  Max similarity: {similarity_matrix.max():.3f}")
        print(f"  Mean similarity: {similarity_matrix[similarity_matrix > 0].mean():.3f}")
        print(f"  Edges before filtering: {np.sum(similarity_matrix > 0) // 2}")
        print(f"  Edges after filtering: {np.sum(similarity_matrix_filtered > 0) // 2}")


        # Create adjacency using top-K neighbors

        adjacency_matrix = np.zeros((self.n_nodes, self.n_nodes))

        for i in range(self.n_nodes):
            # Get similarities for node i
            similarities = similarity_matrix_filtered[i].copy()

            # Exclude self (already set to 0)
            similarities[i] = -np.inf

            # Find top-k most similar nodes
            if np.sum(similarities > 0) > 0:
                # Get indices of top-k similar nodes
                top_k_actual = min(self.top_k, np.sum(similarities > 0))
                top_k_indices = np.argsort(similarities)[-top_k_actual:]

                # Add edges with weights (use original similarities)
                for j in top_k_indices:
                    if similarities[j] > 0:
                        adjacency_matrix[i, j] = similarity_matrix[i, j]

        # Make adjacency symmetric, bidirectional way
        # If i connects to j, then j should connect to i, use maximum weight to preserve strongest connection
        adjacency_matrix = np.maximum(adjacency_matrix, adjacency_matrix.T)

        # Add self-loops
        for i in range(self.n_nodes):
            adjacency_matrix[i, i] = 1.0

        # Statistics and validation

        self._print_graph_statistics(adjacency_matrix)

        return adjacency_matrix, similarity_matrix

    def _print_graph_statistics(self, adj):

        n_nodes = adj.shape[0]

        # Degree (excluding self-loops for analysis)
        adj_no_self = adj.copy()
        np.fill_diagonal(adj_no_self, 0)
        degrees = np.sum(adj_no_self > 0, axis=1)

        # Edge count, Undirected graph
        n_edges = np.sum(adj_no_self > 0) // 2

        # Density
        max_edges = n_nodes * (n_nodes - 1) / 2
        density = n_edges / max_edges if max_edges > 0 else 0

        print(f"\nGraph Statistics (excluding self-loops):")
        print(f"  Total edges: {n_edges}")
        print(f"  Density: {density:.3f}")
        print(f"  Average degree: {np.mean(degrees):.2f}")
        print(f"  Min degree: {np.min(degrees)}")
        print(f"  Max degree: {np.max(degrees)}")

        # Check for isolated nodes
        isolated = np.sum(degrees == 0)
        if isolated > 0:
            print(f" Isolated nodes: {isolated}")
            print(f" (These nodes will only use self-loops)")
        else:
            print(f" All nodes connected to neighbors")

        # Self-loops
        self_loops = np.sum(np.diag(adj) > 0)
        print(f"\nSelf-loops:")
        print(f"  Count: {self_loops}/{n_nodes}")
        if self_loops == n_nodes:
            print(f" All nodes have self-loops (GOOD for GNN)")
        else:
            print(f" Some nodes missing self-loops!")

    def get_edge_list(self, adjacency_matrix):

        edges = []
        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                if adjacency_matrix[i, j] > 0:
                    edges.append((i, j, adjacency_matrix[i, j]))
        return edges

    def get_neighbor_info(self, adjacency_matrix):

        neighbor_info = {}

        for i in range(self.n_nodes):
            neighbors = []
            for j in range(self.n_nodes):
                if i != j and adjacency_matrix[i, j] > 0:
                    neighbors.append((j, adjacency_matrix[i, j]))

            # Sort by weight (descending)
            neighbors.sort(key=lambda x: x[1], reverse=True)
            neighbor_info[i] = neighbors

        return neighbor_info

    def validate_graph(self, adjacency_matrix):

        issues = []

        # Check symmetry
        if not np.allclose(adjacency_matrix, adjacency_matrix.T):
            issues.append("Graph is not symmetric")

        # Check for NaN or Inf
        if np.any(np.isnan(adjacency_matrix)) or np.any(np.isinf(adjacency_matrix)):
            issues.append("Graph contains NaN or Inf values")

        # Check self-loops
        if not np.all(np.diag(adjacency_matrix) > 0):
            issues.append("Some nodes missing self-loops")

        # Check connectivity
        adj_no_self = adjacency_matrix.copy()
        np.fill_diagonal(adj_no_self, 0)
        degrees = np.sum(adj_no_self > 0, axis=1)

        if np.any(degrees == 0):
            isolated_count = np.sum(degrees == 0)
            issues.append(f"{isolated_count} isolated nodes (only self-loops)")

        if issues:
            print("\n Graph Validation Issues:")
            for issue in issues:
                print(f"  - {issue}")
            return False
        else:
            print("\n Graph validation passed!")
            return True
