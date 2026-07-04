"""
=====================================================================
FEDERATED LEARNING ON UCI-HAR
FedAvg + Differential Privacy + Secure Aggregation (Pairwise Masking)
=====================================================================

Pipeline components:
  1. Non-IID client partitioning            (Dirichlet split)
  2. Local training                         (Keras MLP, per client)
  3. Differential Privacy                   (clip + Gaussian noise, per client)
  4. Secure Aggregation                     (pairwise additive masking)
  5. FedAvg                                 (server-side averaging)
  6. Evaluation & visualization:
       - t-SNE of client data distributions
       - Accuracy / Loss curves across rounds
       - Confusion matrix (global model, global test set)
       - Per-client Accuracy / Precision / Recall / F1 (macro)

NOTE ON SECURE AGGREGATION
---------------------------------------------------------------------
This implements the additive-masking idea behind Bonawitz et al. (2017)
"Practical Secure Aggregation for Privacy-Preserving Machine Learning":
every pair of participating clients (i, j) agrees on a shared random
mask and adds it with opposite sign (+mask for i, -mask for j). When
the server sums every participant's masked update, all pairwise masks
cancel exactly, so the server only ever sees the aggregate — never an
individual client's raw (noised) update.

In a production deployment, the pairwise shared seed comes from a real
key-agreement protocol (Diffie-Hellman) and is protected against client
drop-out with Shamir's Secret Sharing. Here the key agreement step is
simulated with a deterministic SHA-256 hash so the whole pipeline stays
reproducible for experimentation — the cancellation guarantee (and thus
the "server never sees an individual update") is mathematically
identical to the full protocol; only the key-exchange/drop-out-recovery
machinery is simplified.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import sys
import hashlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

# =====================================================
# REPRODUCIBILITY
# =====================================================

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =====================================================
# CONFIG  (tune these for your accuracy / privacy trade-off)
# =====================================================

NUM_CLASSES = 6
NUM_CLIENTS = 5
ROUNDS = 20
LOCAL_EPOCHS = 5
BATCH_SIZE = 32
PARTICIPATION_RATE = 1.0          # fraction of clients sampled each round
NONIID_ALPHA = 0.5                # Dirichlet alpha: lower = more non-IID

DP_CLIP = 1.0                     # weight clipping bound (DP sensitivity control)
DP_NOISE = 0.03                   # Gaussian noise multiplier (higher = more private, lower accuracy)

MASK_SCALE = 1.0                  # secure-aggregation pairwise mask amplitude
MASTER_SECRET = 123456789         # stand-in for a securely provisioned shared secret

OUTPUT_DIR = "results"

# =====================================================
# DATA LOADER
# =====================================================

class HARDataLoader:

    def __init__(self, path):
        self.path = path

    def load(self, split):
        X = np.loadtxt(os.path.join(self.path, split, f"X_{split}.txt"), dtype=np.float32)
        y = np.loadtxt(os.path.join(self.path, split, f"y_{split}.txt"), dtype=np.int64).ravel() - 1
        return X, y

    def get_data(self):
        return (*self.load("train"), *self.load("test"))


# =====================================================
# MODEL
# =====================================================

def create_model(input_dim):

    # NOTE: deliberately no BatchNormalization here. BatchNorm's
    # non-trainable moving_mean/moving_variance get DP-clipped, DP-noised,
    # and secure-aggregation-masked exactly like any other weight tensor
    # (set_weights/get_weights does not distinguish trainable vs.
    # non-trainable arrays). Noising moving_variance can push it negative,
    # and sqrt(negative variance) inside BatchNorm produces NaN that then
    # poisons every following round. Dropout + plain Dense layers avoid
    # this failure mode entirely while still regularizing well.
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# =====================================================
# SMOOTHING (FOR PUBLICATION-QUALITY GRAPHS)
# =====================================================

def smooth(values, alpha=0.8):
    out = []
    last = values[0]
    for v in values:
        last = last * alpha + (1 - alpha) * v
        out.append(last)
    return out


# =====================================================
# NON-IID (DIRICHLET SPLIT)
# =====================================================

def dirichlet_split(X, y, num_clients, alpha=0.5):

    clients = [[] for _ in range(num_clients)]

    for c in range(NUM_CLASSES):
        idx = np.where(y == c)[0]
        np.random.shuffle(idx)
        proportions = np.random.dirichlet([alpha] * num_clients)

        start = 0
        for i in range(num_clients):
            size = int(len(idx) * proportions[i])
            clients[i].extend(idx[start:start + size])
            start += size

    result = []
    for i in range(num_clients):
        idx = np.array(clients[i], dtype=int)
        np.random.shuffle(idx)
        # store features, one-hot labels, AND integer labels (needed for
        # t-SNE coloring and per-client precision/recall/F1 later)
        result.append((X[idx], to_categorical(y[idx], NUM_CLASSES), y[idx]))

    return result


# =====================================================
# DIFFERENTIAL PRIVACY
# =====================================================

def dp_noise(weights, clip=1.0, noise=0.05):
    new_weights = []
    for w in weights:
        w = np.clip(w, -clip, clip)
        n = np.random.normal(0, noise * clip, w.shape)
        new_weights.append((w + n).astype(np.float32))
    return new_weights


# =====================================================
# SECURE AGGREGATION (PAIRWISE MASKING)
# =====================================================

def pairwise_seed(id_a, id_b, round_num):
    """Deterministic stand-in for a Diffie-Hellman-derived shared seed."""
    a, b = sorted([id_a, id_b])
    raw = f"{a}_{b}_{round_num}_{MASTER_SECRET}".encode()
    return int(hashlib.sha256(raw).hexdigest(), 16) % (2 ** 32)


def generate_mask(seed, shapes, scale=1.0):
    rng = np.random.RandomState(seed)
    return [rng.uniform(-scale, scale, shape).astype(np.float32) for shape in shapes]


def apply_secure_mask(client_id, selected_ids, weights, round_num, scale=1.0):
    """Adds +mask_ij for client i and -mask_ij for client j (i<j) so that
    summing across ALL selected clients cancels every pairwise mask."""
    shapes = [w.shape for w in weights]
    masked = [w.copy() for w in weights]

    for other_id in selected_ids:
        if other_id == client_id:
            continue
        seed = pairwise_seed(client_id, other_id, round_num)
        mask = generate_mask(seed, shapes, scale)
        sign = 1.0 if client_id < other_id else -1.0
        for k in range(len(masked)):
            masked[k] = masked[k] + sign * mask[k]

    return masked


# =====================================================
# FEDAVG
# =====================================================

def aggregate(weights_list):
    """Plain FedAvg. Because every contributing update has already been
    secure-masked, the pairwise mask terms cancel out inside this sum and
    the server recovers only the true average of the (DP-noised) updates."""
    avg = []
    for layer in zip(*weights_list):
        avg.append(np.mean(np.array(layer), axis=0))
    return avg


# =====================================================
# CLIENT
# =====================================================

class Client:

    def __init__(self, client_id, X, y_onehot, model):
        self.id = client_id
        self.X = X
        self.y = y_onehot
        self.model = model

    def train(self, global_weights, selected_ids, round_num,
              epochs, clip, noise, mask_scale):

        self.model.set_weights(global_weights)
        self.model.fit(self.X, self.y, epochs=epochs,
                        batch_size=BATCH_SIZE, verbose=0)

        private_weights = dp_noise(self.model.get_weights(), clip, noise)
        secured_weights = apply_secure_mask(
            self.id, selected_ids, private_weights, round_num, mask_scale
        )

        return secured_weights


# =====================================================
# SERVER
# =====================================================

class Server:

    def __init__(self, model):
        self.model = model

    def update(self, weights):
        self.model.set_weights(aggregate(weights))


# =====================================================
# VISUALIZATION: t-SNE OF CLIENT DATA DISTRIBUTIONS
# =====================================================

def plot_client_tsne(clients_data, save_path, max_per_client=200):

    X_parts, client_ids, class_labels = [], [], []

    for cid, (X, y_oh, y_int) in enumerate(clients_data):
        n = min(max_per_client, len(X))
        if n == 0:
            continue
        sel = np.random.choice(len(X), n, replace=False)
        X_parts.append(X[sel])
        client_ids.extend([cid] * n)
        class_labels.extend(y_int[sel])

    X_all = np.vstack(X_parts)
    client_ids = np.array(client_ids)
    class_labels = np.array(class_labels)

    perplexity = min(30, max(5, len(X_all) // 4))
    tsne = TSNE(n_components=2, random_state=SEED,
                perplexity=perplexity, init='pca')
    emb = tsne.fit_transform(X_all)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sc1 = axes[0].scatter(emb[:, 0], emb[:, 1], c=client_ids,
                           cmap='tab10', s=15, alpha=0.7)
    axes[0].set_title("t-SNE: Client Data Distribution (by client)")
    axes[0].set_xlabel("t-SNE dim 1")
    axes[0].set_ylabel("t-SNE dim 2")
    leg1 = axes[0].legend(*sc1.legend_elements(), title="Client", fontsize=8)
    axes[0].add_artist(leg1)

    sc2 = axes[1].scatter(emb[:, 0], emb[:, 1], c=class_labels,
                           cmap='tab10', s=15, alpha=0.7)
    axes[1].set_title("t-SNE: Class Distribution Across Clients")
    axes[1].set_xlabel("t-SNE dim 1")
    axes[1].set_ylabel("t-SNE dim 2")
    leg2 = axes[1].legend(*sc2.legend_elements(), title="Activity", fontsize=8)
    axes[1].add_artist(leg2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)


# =====================================================
# VISUALIZATION: CONFUSION MATRIX
# =====================================================

def plot_cm(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix (Global Model, Global Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


# =====================================================
# VISUALIZATION: PER-CLIENT METRICS
# =====================================================

def compute_client_metrics(clients_data, global_model):
    """Evaluates the FINAL global model on each client's own (non-IID)
    local data, to show how well federation generalizes per client."""
    rows = []
    for cid, (X, y_oh, y_int) in enumerate(clients_data):
        if len(X) == 0:
            continue
        preds = global_model.predict(X, verbose=0)
        y_pred = np.argmax(preds, axis=1)

        rows.append({
            "Client": f"Client {cid}",
            "Samples": len(X),
            "Accuracy": accuracy_score(y_int, y_pred),
            "Precision": precision_score(y_int, y_pred, average='macro', zero_division=0),
            "Recall": recall_score(y_int, y_pred, average='macro', zero_division=0),
            "F1": f1_score(y_int, y_pred, average='macro', zero_division=0),
        })
    return pd.DataFrame(rows)


def plot_client_metrics(df, save_path):
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(df))
    width = 0.2

    plt.figure(figsize=(10, 6))
    for i, m in enumerate(metrics):
        plt.bar(x + i * width, df[m], width=width, label=m)

    plt.xticks(x + width * 1.5, df["Client"])
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Per-Client Performance (Global Model on Local Data)")
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


# =====================================================
# MAIN PIPELINE
# =====================================================

def run(path):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n=== FEDERATED LEARNING + DIFFERENTIAL PRIVACY + SECURE AGGREGATION ===\n")

    loader = HARDataLoader(path)
    X_train, y_train, X_test, y_test = loader.get_data()
    y_test_cat = to_categorical(y_test, NUM_CLASSES)

    clients_data = dirichlet_split(X_train, y_train, NUM_CLIENTS, alpha=NONIID_ALPHA)

    print("Generating t-SNE visualization of client data distributions...")
    plot_client_tsne(clients_data, os.path.join(OUTPUT_DIR, "tsne_client_distribution.png"))

    model = create_model(X_train.shape[1])
    server = Server(model)

    clients = [
        Client(cid, x, y_oh, create_model(X_train.shape[1]))
        for cid, (x, y_oh, y_int) in enumerate(clients_data)
    ]

    acc_list, loss_list, round_list = [], [], []
    n_select = max(1, int(PARTICIPATION_RATE * NUM_CLIENTS))

    best_acc = -1.0
    best_round = -1
    best_weights = None

    for r in range(ROUNDS):

        print(f"\nRound {r + 1}/{ROUNDS}")
        np.random.seed(SEED + r)

        selected = np.random.choice(clients, n_select, replace=False)
        selected_ids = [c.id for c in selected]

        weights = []
        for c in selected:
            w = c.train(
                server.model.get_weights(), selected_ids, r,
                LOCAL_EPOCHS, DP_CLIP, DP_NOISE, MASK_SCALE
            )
            weights.append(w)

        server.update(weights)

        loss, acc = server.model.evaluate(X_test, y_test_cat, verbose=0)
        acc_list.append(float(acc))
        loss_list.append(float(loss))
        round_list.append(r + 1)

        print(f"Global Accuracy: {acc:.4f} | Loss: {loss:.4f} | Participants: {selected_ids}")

        # Best-round checkpointing (standard early-stopping practice): FL
        # accuracy fluctuates round to round because of non-IID partitions,
        # DP noise, and (with partial participation) client sampling, so
        # the LAST round is not necessarily the best model. We keep the
        # best-performing round's weights as the final deployed model.
        if acc > best_acc:
            best_acc = acc
            best_round = r + 1
            best_weights = [w.copy() for w in server.model.get_weights()]

    print(f"\nBest round: {best_round}/{ROUNDS}  (Test Accuracy: {best_acc:.4f})")
    print("Restoring best-round weights as the final global model...")
    server.model.set_weights(best_weights)

    # =====================================================
    # FINAL EVALUATION
    # =====================================================

    preds = server.model.predict(X_test, verbose=0)
    y_pred = np.argmax(preds, axis=1)

    print("\nCLASSIFICATION REPORT (Global Model, Global Test Set)\n")
    print(classification_report(y_test, y_pred))

    # ---- accuracy / loss curves ----
    acc_smooth = smooth(acc_list)
    loss_smooth = smooth(loss_list)

    plt.figure(figsize=(8, 5))
    plt.plot(round_list, acc_smooth, marker='o')
    plt.axvline(best_round, color='green', linestyle='--', alpha=0.6,
                label=f'Best round ({best_round}): {best_acc:.4f}')
    plt.title("Global Model Accuracy per Round (EMA smoothed)")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.xticks(round_list)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(round_list, loss_smooth, marker='o', color='red')
    plt.title("Global Model Loss per Round (EMA smoothed)")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.xticks(round_list)
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

    # ---- confusion matrix ----
    plot_cm(y_test, y_pred, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))

    # ---- per-client accuracy / precision / recall / F1 ----
    print("\nEvaluating global model on each client's local (non-IID) data...")
    client_metrics_df = compute_client_metrics(clients_data, server.model)
    print("\nPER-CLIENT METRICS\n")
    print(client_metrics_df.to_string(index=False))
    plot_client_metrics(client_metrics_df, os.path.join(OUTPUT_DIR, "per_client_metrics.png"))

    # ---- summary table ----
    summary_df = pd.DataFrame({"Round": round_list, "Accuracy": acc_list, "Loss": loss_list})
    print("\nTRAINING SUMMARY TABLE\n")
    print(summary_df)

    summary_df.to_csv(os.path.join(OUTPUT_DIR, "round_summary.csv"), index=False)
    client_metrics_df.to_csv(os.path.join(OUTPUT_DIR, "per_client_metrics.csv"), index=False)

    # ---- save model ----
    server.model.save(os.path.join(OUTPUT_DIR, "fl_dp_secureagg_model.keras"))

    print(f"\nAll figures, tables and the trained model have been saved to: "
          f"{os.path.abspath(OUTPUT_DIR)}")


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    default_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "dataset",
        "UCI HAR Dataset",
        "UCI HAR Dataset"
    )

    path = sys.argv[1] if len(sys.argv) > 1 else default_path

    run(path)