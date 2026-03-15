from collections import defaultdict
import numpy as np
import torch


def compute_accuracy(y_true, y_pred):
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


def compute_confusion_matrix(y_true, y_pred, n_classes):

    cm = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def classification_report_manual(cm, class_names):

    n_classes = len(class_names)
    report = {}
    for i, cls_name in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n_classes) if r != i)
        fn = sum(cm[i][c] for c in range(n_classes) if c != i)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = tp + fn
        report[cls_name] = {'precision': precision, 'recall': recall, 'f1-score': f1, 'support': support}
    return report


def print_classification_report(report):

    print("\nClassification Report:")
    for cls, metrics in report.items():
        print(f"{cls:15} | Precision: {metrics['precision']:.2f} | Recall: {metrics['recall']:.2f} "
              f"| F1: {metrics['f1-score']:.2f} | Support: {metrics['support']}")


def get_per_class_accuracy(model, dataloader, device, adj_matrix):

    model.eval()
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    all_predictions = []

    if isinstance(adj_matrix, np.ndarray):
        adj_matrix = torch.FloatTensor(adj_matrix)

    with torch.no_grad():
        for data, labels in dataloader:
            data = data.to(device)
            labels = labels.to(device)
            adj = adj_matrix.to(device)

            outputs = model(data, adj)

            # Handle different output shapes
            if outputs.dim() == 3:  # (batch, n_nodes, n_classes)
                # Average across nodes or take the active node
                outputs = outputs.mean(dim=1)  # (batch, n_classes)

            _, predicted = torch.max(outputs, 1)

            # Convert to numpy
            pred_numpy = predicted.cpu().numpy()
            label_numpy = labels.cpu().numpy()

            # Flatten if needed
            pred_numpy = pred_numpy.flatten()
            label_numpy = label_numpy.flatten()

            # Filter out padding labels (-1 or invalid values)
            valid_mask = label_numpy >= 0
            pred_numpy = pred_numpy[valid_mask]
            label_numpy = label_numpy[valid_mask]

            all_predictions.extend(pred_numpy)

            for pred, label in zip(pred_numpy, label_numpy):
                class_total[int(label)] += 1
                if pred == label:
                    class_correct[int(label)] += 1

    model.train()
    return class_correct, class_total, all_predictions