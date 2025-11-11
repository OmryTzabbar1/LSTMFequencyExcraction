"""
LSTM Frequency Extraction - Standalone Training Script

This runs outside Jupyter to avoid kernel crashes.
Run with: python train_lstm.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import time
import os

print("="*70)
print("LSTM FREQUENCY EXTRACTION TRAINING")
print("="*70)
print(f"\nPyTorch version: {torch.__version__}")
print(f"NumPy version: {np.__version__}")

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ============================================================================
# CONFIGURATION
# ============================================================================

FREQUENCIES = [1, 3, 5, 7]  # Hz
SAMPLING_RATE = 1000  # Hz
DURATION = 10  # seconds
NUM_SAMPLES = SAMPLING_RATE * DURATION  # 10,000
SAMPLES_PER_FREQ = 10000
TOTAL_DATASET_SIZE = SAMPLES_PER_FREQ * 4  # 40,000

# Training config
BATCH_SIZE = 512
LEARNING_RATE = 0.001
NUM_EPOCHS = 20
HIDDEN_SIZE = 128
NUM_LAYERS = 2

# ============================================================================
# SIGNAL GENERATION FUNCTIONS
# ============================================================================

def generate_mixed_signal(frequencies, sampling_rate, duration, seed=None):
    """Generate mixed signal S(t) with random amplitudes and phases."""
    if seed is not None:
        np.random.seed(seed)

    num_samples = int(sampling_rate * duration)
    t = np.linspace(0, duration, num_samples, endpoint=False)

    amplitudes = np.random.uniform(0.8, 1.2, len(frequencies))
    phases = np.random.uniform(0, 2*np.pi, len(frequencies))

    S = np.zeros_like(t)
    for i, f in enumerate(frequencies):
        S += amplitudes[i] * np.sin(2 * np.pi * f * t + phases[i])

    S = S / 4
    return t, S, amplitudes, phases

def generate_target_signal(frequency, sampling_rate, duration):
    """Generate pure target sinusoid."""
    num_samples = int(sampling_rate * duration)
    t = np.linspace(0, duration, num_samples, endpoint=False)
    target = np.sin(2 * np.pi * frequency * t)
    return target

def create_one_hot_encoding(frequency_index, num_frequencies=4):
    """Create one-hot encoding for frequency class."""
    one_hot = np.zeros(num_frequencies)
    one_hot[frequency_index] = 1
    return one_hot

# ============================================================================
# DATASET CLASS
# ============================================================================

class FrequencyExtractionDataset(Dataset):
    """PyTorch Dataset for LSTM frequency extraction."""

    def __init__(self, frequencies, sampling_rate, duration,
                 samples_per_freq, seed=None):
        self.frequencies = frequencies
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.samples_per_freq = samples_per_freq
        self.seed = seed

        self.inputs = []
        self.targets = []

        self._generate_dataset()

    def _generate_dataset(self):
        """Generate dataset - memory efficient version."""
        print(f"\nGenerating dataset with seed={self.seed}...")
        start_time = time.time()

        if self.seed is not None:
            np.random.seed(self.seed)

        num_signals = 100
        samples_per_signal = self.samples_per_freq // num_signals
        num_time_steps = int(self.sampling_rate * self.duration)

        for freq_idx, target_freq in enumerate(self.frequencies):
            print(f"  Frequency {target_freq} Hz: ", end='', flush=True)

            target_signal = generate_target_signal(target_freq,
                                                  self.sampling_rate,
                                                  self.duration)

            one_hot = create_one_hot_encoding(freq_idx, len(self.frequencies))

            for signal_idx in range(num_signals):
                t, mixed_signal, _, _ = generate_mixed_signal(
                    self.frequencies,
                    self.sampling_rate,
                    self.duration,
                    seed=None
                )

                time_indices = np.random.choice(num_time_steps,
                                               size=samples_per_signal,
                                               replace=False)

                for t_idx in time_indices:
                    input_vec = np.concatenate([[mixed_signal[t_idx]], one_hot])
                    target_val = target_signal[t_idx]

                    self.inputs.append(input_vec)
                    self.targets.append(target_val)

                if (signal_idx + 1) % 20 == 0:
                    print(f"{signal_idx + 1}", end='...', flush=True)

            print(f" Done ({self.samples_per_freq} samples)")

        self.inputs = np.array(self.inputs, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)

        elapsed = time.time() - start_time
        print(f"\nDataset complete in {elapsed:.1f}s")
        print(f"  Total samples: {len(self.inputs):,}")
        print(f"  Memory: {self.inputs.nbytes / 1024 / 1024:.2f} MB")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        input_tensor = torch.tensor(self.inputs[idx]).unsqueeze(0)
        target_tensor = torch.tensor([self.targets[idx]]).unsqueeze(0)
        return input_tensor, target_tensor

# ============================================================================
# LSTM MODEL
# ============================================================================

class FrequencyExtractionLSTM(nn.Module):
    """LSTM model for frequency extraction."""

    def __init__(self, input_size=5, hidden_size=64, num_layers=2, output_size=1):
        super(FrequencyExtractionLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden_state=None):
        batch_size = x.size(0)

        if hidden_state is None:
            h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
            c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
            hidden_state = (h_0, c_0)

        lstm_out, hidden = self.lstm(x, hidden_state)
        output = self.fc(lstm_out)

        return output, hidden

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = len(train_loader)

    print(f"  Training: ", end='', flush=True)

    for batch_idx, (batch_inputs, batch_targets) in enumerate(train_loader):
        batch_inputs = batch_inputs.to(device)
        batch_targets = batch_targets.to(device)

        optimizer.zero_grad()
        outputs, _ = model(batch_inputs, hidden_state=None)
        loss = criterion(outputs, batch_targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 10 == 0:
            print(f".", end='', flush=True)

    avg_loss = total_loss / num_batches
    print(f" Done")
    return avg_loss

def evaluate(model, data_loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch_inputs, batch_targets in data_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)

            outputs, _ = model(batch_inputs, hidden_state=None)
            loss = criterion(outputs, batch_targets)

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    return avg_loss

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*70)
    print("STEP 1: GENERATE DATASETS")
    print("="*70)

    train_dataset = FrequencyExtractionDataset(
        frequencies=FREQUENCIES,
        sampling_rate=SAMPLING_RATE,
        duration=DURATION,
        samples_per_freq=SAMPLES_PER_FREQ,
        seed=1
    )

    test_dataset = FrequencyExtractionDataset(
        frequencies=FREQUENCIES,
        sampling_rate=SAMPLING_RATE,
        duration=DURATION,
        samples_per_freq=SAMPLES_PER_FREQ,
        seed=2
    )

    print("\n" + "="*70)
    print("STEP 2: CREATE DATA LOADERS")
    print("="*70)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")

    print("\n" + "="*70)
    print("STEP 3: CREATE MODEL")
    print("="*70)

    model = FrequencyExtractionLSTM(
        input_size=5,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=1
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    print("\n" + "="*70)
    print("STEP 4: TRAINING")
    print("="*70)

    train_losses = []
    test_losses = []
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        train_losses.append(train_loss)

        test_loss = evaluate(model, test_loader, criterion, device)
        test_losses.append(test_loss)

        scheduler.step(test_loss)

        print(f"  Train MSE: {train_loss:.6f}")
        print(f"  Test MSE:  {test_loss:.6f}")

    total_time = time.time() - start_time

    print("\n" + "="*70)
    print("STEP 5: SAVE RESULTS")
    print("="*70)

    # Save model
    torch.save({
        'epoch': NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_losses[-1],
        'test_loss': test_losses[-1],
        'hyperparameters': {
            'hidden_size': HIDDEN_SIZE,
            'num_layers': NUM_LAYERS,
            'learning_rate': LEARNING_RATE,
            'batch_size': BATCH_SIZE
        }
    }, 'lstm_frequency_extraction_model.pth')
    print("✓ Model saved to lstm_frequency_extraction_model.pth")

    # Save training curves
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, NUM_EPOCHS+1), train_losses, 'b-o', label='Train MSE', linewidth=2)
    plt.plot(range(1, NUM_EPOCHS+1), test_losses, 'r-s', label='Test MSE', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training and Test Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, NUM_EPOCHS+1), train_losses, 'b-o', label='Train MSE', linewidth=2)
    plt.plot(range(1, NUM_EPOCHS+1), test_losses, 'r-s', label='Test MSE', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss (log scale)')
    plt.title('Training and Test Loss (Log Scale)')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    print("✓ Training curves saved to training_curves.png")

    # Generate predictions visualization
    model.eval()
    t_vis, S_vis, _, _ = generate_mixed_signal(FREQUENCIES, SAMPLING_RATE, DURATION, seed=999)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    for freq_idx, freq in enumerate(FREQUENCIES):
        true_target = generate_target_signal(freq, SAMPLING_RATE, DURATION)
        one_hot = create_one_hot_encoding(freq_idx, len(FREQUENCIES))

        inputs = []
        for t_idx in range(len(t_vis)):
            input_vec = np.concatenate([[S_vis[t_idx]], one_hot])
            inputs.append(input_vec)

        inputs = torch.tensor(inputs, dtype=torch.float32).unsqueeze(1).to(device)

        with torch.no_grad():
            predictions, _ = model(inputs, hidden_state=None)
            predictions = predictions.squeeze().cpu().numpy()

        ax = axes[freq_idx]
        samples_to_show = 1000
        ax.plot(t_vis[:samples_to_show], true_target[:samples_to_show],
                'b-', label='True Target', linewidth=2, alpha=0.7)
        ax.plot(t_vis[:samples_to_show], predictions[:samples_to_show],
                'r--', label='LSTM Prediction', linewidth=2, alpha=0.7)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title(f'Frequency {freq} Hz Extraction')
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.savefig('prediction_visualization.png', dpi=150, bbox_inches='tight')
    print("✓ Predictions saved to prediction_visualization.png")

    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"Training MSE:   {train_losses[-1]:.8f}")
    print(f"Testing MSE:    {test_losses[-1]:.8f}")
    print(f"Training time:  {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print(f"Total samples:  {len(train_dataset):,} train, {len(test_dataset):,} test")
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)

if __name__ == "__main__":
    main()
