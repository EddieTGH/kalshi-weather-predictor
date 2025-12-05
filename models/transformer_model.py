"""
Temporal Transformer Model for Weather Prediction

A transformer-based model that processes sequences of weather observations
to predict daily high temperatures.

Architecture:
- Input: Sequence of hourly/multi-hour observations (e.g., last 12 hours)
- Positional encoding: Captures temporal position
- Multi-head self-attention: Learns which past observations are important
- Feed-forward layers: Non-linear transformations
- Output: Predicted daily high temperature

Advantages over XGBoost:
- Can learn complex temporal patterns
- Attention mechanism shows what times of day are most important
- Can handle variable-length sequences
- Better at capturing long-range dependencies
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class PositionalEncoding(nn.Module):
    """
    Adds positional information to input sequences.
    Uses sinusoidal encoding to represent position in the sequence.
    """

    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)

        Returns:
            Tensor with positional encoding added
        """
        return x + self.pe[:x.size(0), :]


class TemporalTransformer(nn.Module):
    """
    Temporal Transformer for weather prediction.

    Takes a sequence of weather observations and predicts the daily high.
    """

    def __init__(
        self,
        input_dim,
        d_model=64,
        nhead=4,
        num_encoder_layers=3,
        dim_feedforward=256,
        dropout=0.1
    ):
        """
        Initialize transformer model.

        Args:
            input_dim: Number of input features per timestep
            d_model: Dimension of model embeddings
            nhead: Number of attention heads
            num_encoder_layers: Number of transformer encoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
        """
        super(TemporalTransformer, self).__init__()

        self.input_dim = input_dim
        self.d_model = d_model

        # Input projection: maps input features to d_model dimensions
        self.input_projection = nn.Linear(input_dim, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False  # (seq_len, batch, features)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers,
            num_layers=num_encoder_layers
        )

        # Output layers
        self.fc1 = nn.Linear(d_model, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, src_mask=None):
        """
        Forward pass.

        Args:
            src: Input sequence (seq_len, batch_size, input_dim)
            src_mask: Optional mask for attention

        Returns:
            Predicted temperature (batch_size, 1)
        """
        # Project input to d_model dimensions
        src = self.input_projection(src) * math.sqrt(self.d_model)

        # Add positional encoding
        src = self.pos_encoder(src)

        # Pass through transformer encoder
        output = self.transformer_encoder(src, src_mask)

        # Use the last timestep's output for prediction
        # (alternatively, could use mean pooling over all timesteps)
        output = output[-1, :, :]  # (batch_size, d_model)

        # Feed-forward layers
        output = F.relu(self.fc1(output))
        output = self.dropout(output)
        output = F.relu(self.fc2(output))
        output = self.fc3(output)

        return output


class WeatherTransformerModel:
    """
    Wrapper class for training and using the temporal transformer.
    Provides scikit-learn-like interface.
    """

    def __init__(
        self,
        input_dim,
        d_model=64,
        nhead=4,
        num_encoder_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        learning_rate=0.001,
        weight_decay=0.0,
        device=None
    ):
        """
        Initialize the weather transformer model.

        Args:
            input_dim: Number of input features
            d_model: Transformer model dimension
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            dim_feedforward: Feedforward dimension
            dropout: Dropout rate
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization strength (default: 0.0)
            device: Device to run on ('cuda' or 'cpu')
        """
        self.input_dim = input_dim
        self.weight_decay = weight_decay

        # Device selection: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'

        # Create model
        self.model = TemporalTransformer(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        ).to(self.device)

        # Optimizer and loss (with L2 regularization via weight_decay)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay  # L2 regularization
        )
        self.criterion = nn.MSELoss()

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_epoch = 0

    def train(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        epochs=100,
        batch_size=32,
        early_stopping_patience=None,
        verbose=True
    ):
        """
        Train the transformer model.

        Args:
            X_train: Training sequences (n_samples, seq_len, n_features)
            y_train: Training targets (n_samples,)
            X_val: Validation sequences (optional)
            y_val: Validation targets (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            early_stopping_patience: Stop if no improvement for N epochs (None = no early stopping)
            verbose: Print progress
        """
        # Convert to tensors
        X_train = torch.FloatTensor(X_train).to(self.device)
        y_train = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)

        if X_val is not None:
            X_val = torch.FloatTensor(X_val).to(self.device)
            y_val = torch.FloatTensor(y_val).unsqueeze(1).to(self.device)

        # Training loop
        self.model.train()

        # Early stopping setup
        epochs_without_improvement = 0
        best_model_state = None

        for epoch in range(epochs):
            # Shuffle training data
            indices = torch.randperm(X_train.size(0))

            epoch_loss = 0
            num_batches = 0

            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i+batch_size]

                # Get batch
                batch_X = X_train[batch_indices]
                batch_y = y_train[batch_indices]

                # Transpose to (seq_len, batch, features) for transformer
                batch_X = batch_X.transpose(0, 1)

                # Forward pass
                self.optimizer.zero_grad()
                output = self.model(batch_X)
                loss = self.criterion(output, batch_y)

                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            avg_train_loss = epoch_loss / num_batches
            self.train_losses.append(avg_train_loss)

            # Validation
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    X_val_t = X_val.transpose(0, 1)
                    val_output = self.model(X_val_t)
                    val_loss = self.criterion(val_output, y_val).item()
                    self.val_losses.append(val_loss)
                self.model.train()

                # Early stopping check
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    epochs_without_improvement = 0
                    # Save best model state
                    best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    if verbose and (epoch + 1) % 10 == 0:
                        print(f"Epoch {epoch+1}/{epochs} - "
                              f"Train Loss: {avg_train_loss:.4f}, "
                              f"Val Loss: {val_loss:.4f} ✓ (best)")
                else:
                    epochs_without_improvement += 1
                    if verbose and (epoch + 1) % 10 == 0:
                        print(f"Epoch {epoch+1}/{epochs} - "
                              f"Train Loss: {avg_train_loss:.4f}, "
                              f"Val Loss: {val_loss:.4f}")

                # Early stopping
                if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
                    print(f"\n⏹️  Early stopping triggered at epoch {epoch+1}")
                    print(f"   No improvement for {early_stopping_patience} epochs")
                    print(f"   Best validation loss: {self.best_val_loss:.4f} (epoch {self.best_epoch+1})")
                    # Restore best model
                    if best_model_state is not None:
                        self.model.load_state_dict(best_model_state)
                        print(f"   ✓ Restored model from epoch {self.best_epoch+1}")
                    break
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}")

        print(f"\n✓ Training complete! Final train loss: {self.train_losses[-1]:.4f}")
        if X_val is not None:
            print(f"  Final validation loss: {self.val_losses[-1]:.4f}")

    def predict(self, X):
        """
        Make predictions.

        Args:
            X: Input sequences (n_samples, seq_len, n_features)

        Returns:
            Predictions (n_samples,)
        """
        self.model.eval()

        with torch.no_grad():
            X = torch.FloatTensor(X).to(self.device)
            X = X.transpose(0, 1)  # (seq_len, batch, features)
            output = self.model(X)
            predictions = output.cpu().numpy().flatten()

        return predictions

    def save_model(self, filepath):
        """Save model to file."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'input_dim': self.input_dim,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, filepath)
        print(f"✓ Model saved to: {filepath}")

    def load_model(self, filepath):
        """Load model from file."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        print(f"✓ Model loaded from: {filepath}")


# Example usage
if __name__ == "__main__":
    print("Temporal Transformer Model - Demo")
    print("=" * 80)

    # Create dummy data
    n_samples = 1000
    seq_len = 12  # 12 hours of observations
    n_features = 8  # temp, wind, humidity, etc.

    X = np.random.randn(n_samples, seq_len, n_features)
    y = np.random.randn(n_samples) * 10 + 50  # temperatures around 50°F

    # Split into train/val
    split = int(0.8 * n_samples)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")

    # Create and train model
    print("\nCreating transformer model...")
    model = WeatherTransformerModel(
        input_dim=n_features,
        d_model=64,
        nhead=4,
        num_encoder_layers=3
    )

    print(f"Model device: {model.device}")
    print("\nTraining...")
    model.train(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)

    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(X_val)

    from sklearn.metrics import mean_absolute_error
    mae = mean_absolute_error(y_val, predictions)
    print(f"\nValidation MAE: {mae:.2f}")

    print("\n" + "=" * 80)
    print("Demo complete! Ready for real weather data.")
