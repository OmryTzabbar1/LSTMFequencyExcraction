"""
Create visualizations from trained LSTM model.
Run after training completes.
"""

import os
# Fix OpenMP conflict BEFORE importing other libraries
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("="*70)
print("LSTM FREQUENCY EXTRACTION - VISUALIZATION")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

FREQUENCIES = [1, 3, 5, 7]
SAMPLING_RATE = 1000
DURATION = 10
HIDDEN_SIZE = 128
NUM_LAYERS = 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_mixed_signal(frequencies, sampling_rate, duration, seed=None):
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
    num_samples = int(sampling_rate * duration)
    t = np.linspace(0, duration, num_samples, endpoint=False)
    target = np.sin(2 * np.pi * frequency * t)
    return target

def create_one_hot_encoding(frequency_index, num_frequencies=4):
    one_hot = np.zeros(num_frequencies)
    one_hot[frequency_index] = 1
    return one_hot

# ============================================================================
# LSTM MODEL
# ============================================================================

class FrequencyExtractionLSTM(nn.Module):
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
# LOAD MODEL
# ============================================================================

print("\nLoading trained model...")

checkpoint = torch.load('lstm_frequency_extraction_model.pth', map_location=device)

model = FrequencyExtractionLSTM(
    input_size=5,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    output_size=1
).to(device)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"✓ Model loaded (Epoch {checkpoint['epoch']})")
print(f"  Train MSE: {checkpoint['train_loss']:.6f}")
print(f"  Test MSE: {checkpoint['test_loss']:.6f}")

# ============================================================================
# CREATE TRAINING CURVES (if loss history exists)
# ============================================================================

print("\nNote: Training curves plot requires loss history from training.")
print("Creating sample training curve with final values...")

# Since we don't have the full history, create a placeholder
# In a real scenario, you'd save the loss lists during training
NUM_EPOCHS = checkpoint['epoch']
train_mse = checkpoint['train_loss']
test_mse = checkpoint['test_loss']

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.axhline(y=train_mse, color='b', linestyle='-', label=f'Train MSE: {train_mse:.6f}')
plt.axhline(y=test_mse, color='r', linestyle='-', label=f'Test MSE: {test_mse:.6f}')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Final Training Results')
plt.legend()
plt.grid(True)
plt.xlim(0, NUM_EPOCHS)

plt.subplot(1, 2, 2)
plt.text(0.5, 0.6, f'Final Train MSE: {train_mse:.6f}',
         ha='center', fontsize=14, transform=plt.gca().transAxes)
plt.text(0.5, 0.4, f'Final Test MSE: {test_mse:.6f}',
         ha='center', fontsize=14, transform=plt.gca().transAxes)
plt.text(0.5, 0.2, f'Trained for {NUM_EPOCHS} epochs',
         ha='center', fontsize=12, transform=plt.gca().transAxes)
plt.axis('off')

plt.tight_layout()
plt.savefig('training_summary.png', dpi=150, bbox_inches='tight')
print("✓ Training summary saved to training_summary.png")

# ============================================================================
# CREATE PREDICTION VISUALIZATIONS
# ============================================================================

print("\nGenerating prediction visualizations...")

# Generate test signal
t_vis, S_vis, _, _ = generate_mixed_signal(FREQUENCIES, SAMPLING_RATE, DURATION, seed=999)

fig, axes = plt.subplots(4, 1, figsize=(14, 12))

for freq_idx, freq in enumerate(FREQUENCIES):
    print(f"  Predicting {freq} Hz...")

    # Generate true target
    true_target = generate_target_signal(freq, SAMPLING_RATE, DURATION)

    # Create one-hot encoding
    one_hot = create_one_hot_encoding(freq_idx, len(FREQUENCIES))

    # Prepare inputs
    inputs = []
    for t_idx in range(len(t_vis)):
        input_vec = np.concatenate([[S_vis[t_idx]], one_hot])
        inputs.append(input_vec)

    inputs = torch.tensor(inputs, dtype=torch.float32).unsqueeze(1).to(device)

    # Predict
    with torch.no_grad():
        predictions, _ = model(inputs, hidden_state=None)
        predictions = predictions.squeeze().cpu().numpy()

    # Calculate MSE for this frequency
    mse = np.mean((predictions - true_target)**2)

    # Plot
    ax = axes[freq_idx]
    samples_to_show = 1000  # First 1 second
    ax.plot(t_vis[:samples_to_show], true_target[:samples_to_show],
            'b-', label='True Target', linewidth=2, alpha=0.7)
    ax.plot(t_vis[:samples_to_show], predictions[:samples_to_show],
            'r--', label='LSTM Prediction', linewidth=2, alpha=0.7)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(f'Frequency {freq} Hz Extraction (MSE: {mse:.6f})')
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig('prediction_visualization.png', dpi=150, bbox_inches='tight')
print("✓ Predictions saved to prediction_visualization.png")

# ============================================================================
# CREATE SIGNAL COMPARISON
# ============================================================================

print("\nGenerating signal comparison...")

plt.figure(figsize=(14, 8))

# Mixed signal
plt.subplot(2, 1, 1)
plt.plot(t_vis[:1000], S_vis[:1000], 'k-', linewidth=1.5, label='Mixed Signal S(t)')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('Input: Mixed Signal (4 frequencies combined)')
plt.legend()
plt.grid(True)

# Individual extracted frequencies
plt.subplot(2, 1, 2)
for freq_idx, freq in enumerate(FREQUENCIES):
    target = generate_target_signal(freq, SAMPLING_RATE, DURATION)
    plt.plot(t_vis[:1000], target[:1000],
             label=f'Target {freq} Hz', alpha=0.7, linewidth=1.5)

plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title('Output: Individual Pure Sinusoids (LSTM extracts these)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('signal_comparison.png', dpi=150, bbox_inches='tight')
print("✓ Signal comparison saved to signal_comparison.png")

print("\n" + "="*70)
print("VISUALIZATION COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  1. training_summary.png")
print("  2. prediction_visualization.png")
print("  3. signal_comparison.png")
print("  4. lstm_frequency_extraction_model.pth (already exists)")
print("\n" + "="*70)
