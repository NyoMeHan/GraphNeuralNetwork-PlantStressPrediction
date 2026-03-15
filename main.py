import torch.nn as nn
from visualization.Visualization import *
from baseline_model.BaselineDecisionTree import *
from preprocessor.PlantDataPreprocessor import *
from model.TrainAndEvaluate import TrainAndEvaluate
from model.GraphConstructor import GraphConstructor
from model.TGCN import TGCN
from util.Util import *
from configs.hyperparams import *
import warnings

warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)


def main():
    print("=" * 70)
    print(" T-GCN FOR PLANT STRESS LEVEL PREDICTION")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Load and preprocess data
    print("=" * 70)
    print("\n[1] Loading and preprocessing data...")
    preprocessor = PlantDataPreprocessor('data/plant_health_data.csv')
    X, y, plant_ids, timestamps, feature_cols = preprocessor.preprocess()
    label_mapping = preprocessor.get_label_mapping()
    print(f"* Loaded {len(X)} samples from {len(np.unique(plant_ids))} plants")
    print(f"* Features: {len(feature_cols)} sensor measurements")
    print(f"* Label mapping: {label_mapping}")

    # Build graph based on plant similarity
    print("\n" + "=" * 70)
    print("[2] Constructing graph based on feature similarity...")
    n_plants = len(np.unique(plant_ids))

    # Calculate average features per plant for graph construction
    plant_avg_features = np.zeros((n_plants, X.shape[1]))
    for i, plant_id in enumerate(np.unique(plant_ids)):
        plant_mask = plant_ids == plant_id
        plant_avg_features[i] = X[plant_mask].mean(axis=0)

    graph_constructor = GraphConstructor(n_plants, method=SIMILARITY_METHOD, top_k=TOP_K_NEIGHBORS)
    adj_matrix, similarity_matrix = graph_constructor.build_adjacency_matrix(plant_avg_features)
    edge_list = graph_constructor.get_edge_list(adj_matrix)

    print(f"* Graph constructed with {len(edge_list)} edges")
    print(f"* Average node degree: {adj_matrix.sum() / n_plants:.2f}")
    print(f"* Graph density: {len(edge_list) / (n_plants * (n_plants - 1) / 2):.3f}")

    # Visualize graph
    print("\n" + "=" * 70)
    print("[3] Visualizing graph structure...")
    Visualization.visualize_graph(adj_matrix, similarity_matrix, plant_avg_features, y,
                                  'visualization/plant_graph_visualization.png')

    # Split data for baseline_model
    print("\n" + "=" * 70)
    print("[4] Training baseline Decision Tree (from scratch)...")
    print("-" * 70)
    # For Decision Tree
    X_train, y_train, X_test, y_test = preprocessor.split_for_decision_tree()

    # Train baseline model
    baseline = BaselineDecisionTree(max_depth=3, min_samples_split=30, min_samples_leaf=15)
    baseline.train(X_train, y_train)
    y_pred_dt, acc_dt = baseline.evaluate(X_train, y_train, X_test, y_test, preprocessor.label_encoder)

    # Check if Decision Tree is overfitting
    y_pred_train_dt = baseline.predict(X_train)
    train_acc_dt = accuracy_score(y_train, y_pred_train_dt)

    print(f"\n*** Decision Tree Summary ***")
    print(f"   Training Accuracy: {train_acc_dt:.4f}")
    print(f"   Test Accuracy:     {acc_dt:.4f}")
    print(f"   Overfitting Gap:   {(train_acc_dt - acc_dt):.4f}")

    if train_acc_dt - acc_dt > 0.15:
        print(f" ! High overfitting detected!")
    elif train_acc_dt - acc_dt < 0.08:
        print(f" * Good generalization!")

    # Calculate per-class accuracy for Decision Tree
    from sklearn.metrics import confusion_matrix
    cm_dt = confusion_matrix(y_test, y_pred_dt)
    per_class_acc_dt = cm_dt.diagonal() / cm_dt.sum(axis=1)

    print(f"\n*** Per-Class Accuracy (Decision Tree) ***")
    for idx, class_name in enumerate(preprocessor.label_encoder.classes_):
        print(f"   {class_name}: {per_class_acc_dt[idx]:.4f}")

    # Visualize per-class accuracy for Decision Tree
    Visualization.plot_per_class_accuracy(
        per_class_acc_dt,
        preprocessor.label_encoder.classes_,
        'Decision Tree',
        'visualization/dt_per_class_accuracy.png'
    )

    # Create datasets for T-GCN
    print("\n" + "=" * 70)
    print("[5] Creating temporal sequences for T-GCN...")
    train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset, n_plants, n_features = preprocessor.split_for_tgcn(
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
        train_ratio=0.8
    )
    print(f" Created {len(train_loader.dataset)} training and {len(test_loader.dataset)} test sequences")

    # Initialize T-GCN model
    print("\n" + "=" * 70)
    print("[6] Initializing T-GCN model...")
    print("-" * 70)
    model = TGCN(
        n_nodes=n_plants,
        n_features=X.shape[1],
        gcn_hidden=GCN_HIDDEN,
        gru_hidden=GRU_HIDDEN,
        n_classes=N_CLASSES,
        dropout=DROPOUT
    ).to(device)

    print(f"\n*** HYPERPARAMETERS (Optimized) ***")
    print(f"   Sequence Length: {SEQ_LEN}")
    print(f"   GCN Hidden: {GCN_HIDDEN}, GRU Hidden: {GRU_HIDDEN}")
    print(f"   Top-K Neighbors: {TOP_K_NEIGHBORS}")
    print(f"   Batch Size: {BATCH_SIZE}, Epochs: {EPOCHS}")
    print(f"   Learning Rate: {LEARNING_RATE}, Dropout: {DROPOUT}")
    print(f"\n Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Model structure:")
    print(f"   - 2 GCN layers ({X.shape[1]} → {GCN_HIDDEN} → {GCN_HIDDEN})")
    print(f"   - 1-layer GRU ({GCN_HIDDEN} → {GRU_HIDDEN})")
    print(f"   - 2 FC layers ({GRU_HIDDEN} → 64 → {N_CLASSES})")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Learning rate scheduler
    scheduler = None
    if USE_LR_SCHEDULER:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        print("Learning rate scheduler enabled")

    # Train T-GCN with early stopping
    print("\n" + "=" * 70)
    print("[7] Training T-GCN model...")
    print("-" * 70)

    train_losses = []
    train_accs = []
    best_acc = 0
    patience_counter = 0
    best_model_state = None

    for epoch in range(EPOCHS):
        loss, acc = TrainAndEvaluate.train_tgcn(model, train_loader, criterion, optimizer, device, adj_matrix)
        train_losses.append(loss)
        train_accs.append(acc)

        # Learning rate scheduling
        if USE_LR_SCHEDULER:
            scheduler.step(loss)

        # Early stopping based on accuracy
        if acc > best_acc:
            best_acc = acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}] - Loss: {loss:.4f}, Accuracy: {acc:.4f}, Best: {best_acc:.4f}")

        # Early stopping
        if patience_counter >= PATIENCE:
            print(f"\n ! Early stopping at epoch {epoch + 1} (no improvement for {PATIENCE} epochs)")
            break

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n Loaded best model with training accuracy: {best_acc:.4f}")

    print("-" * 70)

    # Plot training history
    Visualization.plot_training_history(train_losses, train_accs, 'visualization/tgcn_training_history.png')

    # Evaluate T-GCN on test set
    print("\n" + "=" * 70)
    print("[8] Evaluating T-GCN model on test set...")
    print("-" * 70)

    y_pred_tgcn, y_true_tgcn, acc_tgcn = TrainAndEvaluate.evaluate_tgcn(
        model, test_loader, criterion, device, adj_matrix, preprocessor.label_encoder
    )

    print(f"\n*** T-GCN Test Summary ***")
    print(f"   Training Accuracy: {best_acc:.4f}")
    print(f"   Test Accuracy:     {acc_tgcn:.4f}")
    print(f"   Overfitting Gap:   {(best_acc - acc_tgcn):.4f}")

    if best_acc - acc_tgcn > 0.10:
        print(f"   ! Some overfitting detected")
    elif best_acc - acc_tgcn < 0.05:
        print(f"   * Excellent generalization!")

    # Calculate per-class accuracy for T-GCN
    cm_tgcn = confusion_matrix(y_true_tgcn, y_pred_tgcn)
    per_class_acc_tgcn = cm_tgcn.diagonal() / cm_tgcn.sum(axis=1)

    print(f"\n*** Per-Class Accuracy (T-GCN) ***")
    for idx, class_name in enumerate(preprocessor.label_encoder.classes_):
        print(f"   {class_name}: {per_class_acc_tgcn[idx]:.4f}")

    # Visualize per-class accuracy for T-GCN
    Visualization.plot_per_class_accuracy(
        per_class_acc_tgcn,
        preprocessor.label_encoder.classes_,
        'T-GCN',
        'visualization/tgcn_per_class_accuracy.png'
    )

    # Visualize comparison of per-class accuracy
    print("\n" + "=" * 70)
    print("Generating per-class accuracy comparison...")
    Visualization.plot_per_class_comparison(
        per_class_acc_dt,
        per_class_acc_tgcn,
        preprocessor.label_encoder.classes_,
        'visualization/per_class_accuracy_comparison.png'
    )

    # Final comparison
    print("\n" + "=" * 70)
    print("*** FINAL MODEL COMPARISON ***")
    print("=" * 70)

    # Create comparison table
    print(f"\n{'Model':<25} {'Train Acc':<12} {'Test Acc':<12} {'Gap':<12}")
    print("-" * 70)
    print(f"{'Decision Tree':<25} {train_acc_dt:<12.4f} {acc_dt:<12.4f} {(train_acc_dt - acc_dt):<12.4f}")
    print(f"{'T-GCN':<25} {best_acc:<12.4f} {acc_tgcn:<12.4f} {(best_acc - acc_tgcn):<12.4f}")
    print("-" * 70)

    # Calculate improvement
    improvement = (acc_tgcn - acc_dt) / acc_dt * 100
    improvement_abs = (acc_tgcn - acc_dt)
    sign = "+" if improvement >= 0 else ""

    print(f"\n*** Performance Analysis ***")
    print(f"   T-GCN vs Decision Tree:    {sign}{improvement_abs:.4f} ({sign}{improvement:.2f}%)")

    if acc_tgcn > acc_dt:
        print(f"   T-GCN outperforms baseline by {improvement:.2f}%")
    elif acc_tgcn > 0.90:
        print(f"   T-GCN achieves excellent accuracy: {acc_tgcn:.1%}")
    else:
        print(f"   T-GCN performance is comparable to baseline")

    # Visualize overall accuracy comparison
    print("\nGenerating overall accuracy comparison chart...")
    Visualization.plot_model_comparison(
        model_names=['Decision Tree', 'T-GCN'],
        train_accs=[train_acc_dt, best_acc],
        test_accs=[acc_dt, acc_tgcn],
        save_path='visualization/model_accuracy_comparison.png'
    )

    # Generalization comparison
    print(f"\n*** Generalization Comparison ***")
    dt_gap = train_acc_dt - acc_dt
    tgcn_gap = best_acc - acc_tgcn

    print(f"   Decision Tree Gap:  {dt_gap:.4f}", end="")
    if dt_gap < 0.10:
        print(" (Good)")
    elif dt_gap < 0.15:
        print(" (Moderate)")
    else:
        print(" (Overfitting)")

    print(f"   T-GCN Gap: {tgcn_gap:.4f}", end="")
    if tgcn_gap < 0.10:
        print(" (Good)")
    elif tgcn_gap < 0.15:
        print(" (Moderate)")
    else:
        print(" (Overfitting)")

    # Winner
    print(f"\n Best Model: ", end="")
    if acc_tgcn > acc_dt + 0.02:
        print(f"T-GCN (Test Accuracy: {acc_tgcn:.4f})")
    elif acc_dt > acc_tgcn + 0.02:
        print(f"Decision Tree (Test Accuracy: {acc_dt:.4f})")
    else:
        print(f"Tie - Both models perform similarly")

    print("=" * 70)

    # Summary
    print("\n" + "=" * 70)
    print(" DETAILED RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n 1. Decision Tree Baseline (From Scratch):")
    print(f"    Configuration: max_depth=3, min_samples_split=30, min_samples_leaf=15")
    print(f"    Training Accuracy:    {train_acc_dt:.4f}")
    print(f"    Test Accuracy:        {acc_dt:.4f}")
    print(f"    Generalization:       {'Good' if dt_gap < 0.10 else 'Needs Improvement'}")

    print(f"\n 2. T-GCN Model:")
    print(f"    Configuration: SEQ_LEN={SEQ_LEN}, GCN_HIDDEN={GCN_HIDDEN}, GRU_HIDDEN={GRU_HIDDEN}")
    print(f"    Training Accuracy:    {best_acc:.4f}")
    print(f"    Test Accuracy:        {acc_tgcn:.4f}")
    print(f"    Generalization:       {'Good' if tgcn_gap < 0.10 else 'Needs Improvement'}")

    print(f"\n 3. Performance Improvement:")
    print(f"    Absolute:             {sign}{improvement_abs:.4f}")
    print(f"    Relative:             {sign}{improvement:.2f}%")

    print(f"\n 4. Files Generated:")
    print(f"     1) visualization/plant_graph_visualization.png")
    print(f"     2) visualization/tgcn_training_history.png")
    print(f"     3) visualization/dt_per_class_accuracy.png")
    print(f"     4) visualization/tgcn_per_class_accuracy.png")
    print(f"     5) visualization/per_class_accuracy_comparison.png")
    print(f"     6) visualization/model_accuracy_comparison.png")

    print("\n" + "=" * 70)
    print("TRAINING AND EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()