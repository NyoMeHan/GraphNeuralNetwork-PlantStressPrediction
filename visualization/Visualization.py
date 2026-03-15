import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class Visualization:
    @staticmethod
    def visualize_graph(adj_matrix, similarity_matrix, node_features, labels, save_path='visualization/graph_visualization.png'):

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Create NetworkX graph
        G = nx.from_numpy_array(adj_matrix)

        # Plot 1: Graph structure with node health status
        ax1 = axes[0]
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        # Color nodes by average health status
        node_colors = []
        for node in range(len(adj_matrix)):
            avg_label = labels[labels >= 0].mean() if len(labels[labels >= 0]) > 0 else 1
            node_colors.append(avg_label)

        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                               node_size=800, cmap='RdYlGn_r',
                               vmin=0, vmax=2, ax=ax1)
        nx.draw_networkx_edges(G, pos, alpha=0.5, width=2, ax=ax1)
        nx.draw_networkx_labels(G, pos, labels={i: f'P{i + 1}' for i in range(len(adj_matrix))},
                                font_size=10, font_weight='bold', ax=ax1)

        ax1.set_title('Plant Similarity Graph Structure\n(Nodes: Plants, Edges: Similarity Relations)',
                      fontsize=14, fontweight='bold')
        ax1.axis('off')

        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', norm=plt.Normalize(vmin=0, vmax=2))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax1, fraction=0.046, pad=0.04)
        cbar.set_label('Health Status\n(0=Healthy, 2=High Stress)', rotation=270, labelpad=25)

        # Plot 2: Similarity heatmap
        ax2 = axes[1]
        sns.heatmap(similarity_matrix, annot=True, fmt='.2f', cmap='YlOrRd',
                    xticklabels=[f'P{i + 1}' for i in range(len(adj_matrix))],
                    yticklabels=[f'P{i + 1}' for i in range(len(adj_matrix))],
                    ax=ax2, cbar_kws={'label': 'Similarity Score'})
        ax2.set_title('Plant Feature Similarity Matrix\n(Based on Sensor Measurements)',
                      fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n Graph visualization saved to: {save_path}")
        plt.close()

    @staticmethod
    def plot_training_history(train_losses, train_accs, save_path='training_history.png'):

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        epochs = range(1, len(train_losses) + 1)

        ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('T-GCN Training Loss', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(epochs, train_accs, 'g-', linewidth=2, label='Training Accuracy')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('T-GCN Training Accuracy', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f" Training history saved to: {save_path}")
        plt.close()

    @staticmethod
    def plot_confusion_matrices(y_true_dt, y_pred_dt, y_true_tgcn, y_pred_tgcn,
                                label_encoder, save_path='confusion_matrices.png'):

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Decision Tree
        cm_dt = confusion_matrix(y_true_dt, y_pred_dt)
        sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', ax=ax1,
                    xticklabels=label_encoder.classes_,
                    yticklabels=label_encoder.classes_)
        ax1.set_title('Decision Tree\nConfusion Matrix', fontsize=14, fontweight='bold')
        ax1.set_ylabel('True Label', fontsize=12)
        ax1.set_xlabel('Predicted Label', fontsize=12)

        # T-GCN
        cm_tgcn = confusion_matrix(y_true_tgcn, y_pred_tgcn)
        sns.heatmap(cm_tgcn, annot=True, fmt='d', cmap='Greens', ax=ax2,
                    xticklabels=label_encoder.classes_,
                    yticklabels=label_encoder.classes_)
        ax2.set_title('T-GCN\nConfusion Matrix', fontsize=14, fontweight='bold')
        ax2.set_ylabel('True Label', fontsize=12)
        ax2.set_xlabel('Predicted Label', fontsize=12)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f" Confusion matrices saved to: {save_path}")
        plt.close()

    @staticmethod
    def plot_per_class_accuracy(per_class_acc, class_names, model_name, save_path):

        plt.figure(figsize=(10, 6))

        # Create bar plot
        x_pos = np.arange(len(class_names))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(class_names)))
        bars = plt.bar(x_pos, per_class_acc, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

        # Add value labels on bars
        for i, (bar, acc) in enumerate(zip(bars, per_class_acc)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{acc:.3f}',
                     ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Customize plot
        plt.xlabel('Stress Level', fontsize=12, fontweight='bold')
        plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
        plt.title(f'Per-Class Accuracy: {model_name}', fontsize=14, fontweight='bold', pad=20)
        plt.xticks(x_pos, class_names, rotation=45, ha='right')
        plt.ylim([0, 1.0])
        plt.grid(axis='y', alpha=0.3, linestyle='--')

        # Add horizontal line at mean accuracy
        mean_acc = np.mean(per_class_acc)
        plt.axhline(y=mean_acc, color='r', linestyle='--', linewidth=2,
                    label=f'Mean: {mean_acc:.3f}', alpha=0.7)
        plt.legend(loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" Saved per-class accuracy plot to {save_path}")

    @staticmethod
    def plot_per_class_comparison(per_class_acc_dt, per_class_acc_tgcn, class_names, save_path):

        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(class_names))
        width = 0.35

        # Create bars
        bars1 = ax.bar(x - width / 2, per_class_acc_dt, width, label='Decision Tree',
                       color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width / 2, per_class_acc_tgcn, width, label='T-GCN',
                       color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.5)

        # Add value labels on bars
        def add_labels(bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{height:.3f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

        add_labels(bars1)
        add_labels(bars2)

        # Customize plot
        ax.set_xlabel('Stress Level', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Per-Class Accuracy Comparison: Decision Tree vs T-GCN',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_ylim([0, 1.0])
        ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Add improvement indicators
        for i, (acc_dt, acc_tgcn) in enumerate(zip(per_class_acc_dt, per_class_acc_tgcn)):
            diff = acc_tgcn - acc_dt
            if abs(diff) > 0.01:  # Only show if difference is significant
                y_pos = max(acc_dt, acc_tgcn) + 0.02
                color = 'green' if diff > 0 else 'red'
                symbol = '▲' if diff > 0 else '▼'
                ax.text(i, y_pos, f'{symbol}{abs(diff):.3f}',
                        ha='center', va='bottom', fontsize=8,
                        color=color, fontweight='bold')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" Saved per-class comparison plot to {save_path}")

    @staticmethod
    def plot_model_comparison(model_names, train_accs, test_accs, save_path):

        fig, (ax1) = plt.subplots(1, figsize=(14, 6))

        # Subplot 1: Bar chart comparison
        x = np.arange(len(model_names))
        width = 0.35

        bars1 = ax1.bar(x - width / 2, train_accs, width, label='Training Accuracy',
                        color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax1.bar(x + width / 2, test_accs, width, label='Test Accuracy',
                        color='#9b59b6', alpha=0.8, edgecolor='black', linewidth=1.5)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2., height,
                         f'{height:.4f}',
                         ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax1.set_title('Training vs Test Accuracy', fontsize=13, fontweight='bold', pad=15)
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names)
        ax1.set_ylim([0, 1.0])
        ax1.legend(loc='lower right', fontsize=10)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')

        # Subplot 2: Generalization gap comparison
        # gaps = [train_acc - test_acc for train_acc, test_acc in zip(train_accs, test_accs)]
        # colors = ['#e74c3c' if gap > 0.10 else '#f39c12' if gap > 0.05 else '#2ecc71' for gap in gaps]

        # bars3 = ax2.bar(model_names, gaps, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        #
        # # Add value labels
        # for bar in bars3:
        #     height = bar.get_height()
        #     ax2.text(bar.get_x() + bar.get_width() / 2., height,
        #              f'{height:.4f}',
        #              ha='center', va='bottom', fontsize=10, fontweight='bold')
        #
        # ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
        # ax2.set_ylabel('Generalization Gap\n(Train Acc - Test Acc)', fontsize=11, fontweight='bold')
        # ax2.set_title('Overfitting Analysis', fontsize=13, fontweight='bold', pad=15)
        # ax2.set_ylim([0, max(gaps) * 1.2])
        # ax2.grid(axis='y', alpha=0.3, linestyle='--')
        #
        # # Add threshold lines
        # ax2.axhline(y=0.05, color='green', linestyle='--', linewidth=1.5,
        #             label='Excellent (<0.05)', alpha=0.7)
        # ax2.axhline(y=0.10, color='orange', linestyle='--', linewidth=1.5,
        #             label='Good (<0.10)', alpha=0.7)
        # ax2.legend(loc='upper right', fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" Saved model comparison plot to {save_path}")

