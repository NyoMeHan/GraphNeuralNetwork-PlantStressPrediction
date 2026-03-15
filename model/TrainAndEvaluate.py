from util.Util import *
import warnings
warnings.filterwarnings('ignore')


class TrainAndEvaluate:
    @staticmethod
    def train_tgcn(model, train_loader, criterion, optimizer, device, adj_matrix):

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        adj = torch.FloatTensor(adj_matrix).to(device)

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch, adj)  # (batch, n_nodes, n_classes)

            # Reshape for loss calculation
            outputs_flat = outputs.view(-1, outputs.size(-1))
            y_flat = y_batch.view(-1)

            # Only compute loss for valid labels (non-zero nodes)
            mask = y_flat >= 0
            loss = criterion(outputs_flat[mask], y_flat[mask])

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Calculate accuracy
            _, predicted = torch.max(outputs_flat[mask], 1)
            correct += (predicted == y_flat[mask]).sum().item()
            total += mask.sum().item()

        return total_loss / len(train_loader), correct / total if total > 0 else 0

    @staticmethod
    def evaluate_tgcn(model, test_loader, criterion, device, adj_matrix, label_encoder):

        model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []

        adj = torch.FloatTensor(adj_matrix).to(device)

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                outputs = model(X_batch, adj)
                outputs_flat = outputs.view(-1, outputs.size(-1))
                y_flat = y_batch.view(-1)

                mask = y_flat >= 0
                loss = criterion(outputs_flat[mask], y_flat[mask])
                total_loss += loss.item()

                _, predicted = torch.max(outputs_flat[mask], 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y_flat[mask].cpu().numpy())

        accuracy = compute_accuracy(all_labels, all_preds)

        print("\n" + "=" * 60)
        print("T-GCN MODEL RESULTS")
        print("=" * 60)
        print(f"\nAccuracy: {accuracy:.4f}")

        class_names = ["Healthy", "High Stress", "Moderate Stress"]
        num_classes = len(class_names)
        cm = compute_confusion_matrix(all_labels, all_preds, num_classes)
        print("\nClassification Report:")
        print(classification_report_manual(cm, class_names))

        #print(classification_report_manual(all_labels, all_preds))

        return all_preds, all_labels, accuracy



