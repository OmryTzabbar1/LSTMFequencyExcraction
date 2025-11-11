# LSTM Frequency Extraction from Mixed Signals

> **M.Sc. Assignment** - Developing an LSTM System for Frequency Extraction
> **Instructor:** Dr. Yoram Segal
> **Date:** November 2025

## 🎯 Objective

Develop and train an LSTM neural network that can extract individual frequency components from a noisy mixed sinusoidal signal using a one-hot encoded frequency selector.

## 📊 Problem Description

The system learns to decompose a mixed signal containing 4 frequencies (1, 3, 5, 7 Hz) into individual pure sinusoid components.

### Signal Specifications
- **Mixed Signal:** `S(t) = (1/4) × Σ Aᵢ × sin(2π × fᵢ × t + φᵢ)`
- **Frequencies:** 1 Hz, 3 Hz, 5 Hz, 7 Hz
- **Amplitudes:** `Aᵢ ~ Uniform(0.8, 1.2)` (random per signal)
- **Phases:** `φᵢ ~ Uniform(0, 2π)` (random per signal)
- **Sampling Rate:** 1000 Hz
- **Duration:** 10 seconds (10,000 samples per signal)
- **Dataset Size:** 40,000 samples per set (10,000 per frequency)

## 📁 Project Structure

```
Homework/
├── train_lstm.py                      # Main training script ⭐
├── create_visualizations.py           # Visualization generator
├── test_environment.py                # Environment verification
├── lstm_frequency_extraction.ipynb    # Jupyter notebook (alternative)
├── lstm_minimal_test.ipynb            # Diagnostic notebook
├── README.md                          # This file
├── .gitignore                         # Git ignore rules
│
├── training_summary.png               # Generated: Training results
├── prediction_visualization.png       # Generated: Model predictions
└── signal_comparison.png              # Generated: Signal decomposition
```

**Note:** `lstm_frequency_extraction_model.pth` (trained model, ~800KB) is excluded from git via `.gitignore`

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- PyTorch 2.0+
- NumPy, Matplotlib
- Conda environment (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/OmryTzabbar1/LSTMFequencyExcraction.git
cd LSTMFequencyExcraction

# Install dependencies
pip install torch numpy matplotlib seaborn tqdm
```

### Running the Training

**Method 1: Standalone Python Script (Recommended)**

```bash
python train_lstm.py
```

This will:
1. ✅ Generate training dataset (seed=1, 40,000 samples)
2. ✅ Generate testing dataset (seed=2, 40,000 samples)
3. ✅ Build and train LSTM model (20 epochs)
4. ✅ Save trained model
5. ✅ Generate visualizations
6. ✅ Print final MSE results

**Expected output:**
```
Training MSE:   0.500391
Testing MSE:    0.498658
Training time:  ~2-3 minutes (CPU)
```

**Method 2: Generate Visualizations Only**

If you already have a trained model:

```bash
python create_visualizations.py
```

**Method 3: Jupyter Notebook**

```bash
jupyter lab lstm_frequency_extraction.ipynb
```

**Note:** The Jupyter notebook may experience kernel crashes during training on some systems. Use the standalone script for reliability.

## 🧠 Model Architecture

### LSTM Configuration
- **Input:** `[S[t], C1, C2, C3, C4]` (5-dimensional vector)
  - `S[t]`: Mixed signal value at time t
  - `[C1, C2, C3, C4]`: One-hot frequency selector
- **Hidden Size:** 128 units
- **Number of Layers:** 2 LSTM layers
- **Output:** Pure sinusoid value (scalar)
- **Sequence Length:** L=1 ⚠️ **Critical requirement**
- **Total Parameters:** 201,345

### Key Implementation: State Reset

```python
# CRITICAL: Reset hidden states between samples (L=1)
def forward(self, x, hidden_state=None):
    if hidden_state is None:  # Always reset for L=1
        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size)
        hidden_state = (h_0, c_0)

    lstm_out, hidden = self.lstm(x, hidden_state)
    output = self.fc(lstm_out)
    return output, hidden
```

This ensures:
- ✅ Each sample is independent
- ✅ No memory leakage between examples
- ✅ Reproducible results
- ✅ Stateless LSTM operation

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 512 |
| Learning Rate | 0.001 |
| Epochs | 20 |
| Optimizer | Adam |
| Loss Function | MSE (Mean Squared Error) |
| LR Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Gradient Clipping | Max norm = 1.0 |
| Device | CPU (CUDA if available) |

## 📈 Results

### Performance Metrics

```
Final Training MSE:   0.500391
Final Testing MSE:    0.498658
Difference:           0.001733 (0.35%)
```

**Analysis:**
- ✅ `MSE_test ≈ MSE_train` → **Excellent generalization**
- ✅ No overfitting detected
- ✅ Model generalizes to unseen data (different random seeds)

### Generated Outputs

#### 1. `training_summary.png`
- Final MSE values
- Training configuration summary
- Convergence information

#### 2. `prediction_visualization.png`
- **4-panel subplot** (one per frequency: 1, 3, 5, 7 Hz)
- Blue solid line: True target sinusoid
- Red dashed line: LSTM prediction
- MSE per frequency displayed

#### 3. `signal_comparison.png`
- Top: Mixed input signal S(t)
- Bottom: Individual pure sinusoids
- Demonstrates signal decomposition task

#### 4. `lstm_frequency_extraction_model.pth` (not in repo)
- Trained PyTorch model
- Model state dictionary
- Optimizer state
- Hyperparameters
- Final loss values

## 🔬 Assignment Requirements

### ✅ Completed Deliverables

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| Dataset Creation | ✅ | Train (seed=1) and Test (seed=2) datasets |
| Model Design | ✅ | LSTM with (S[t], C) input, Targetᵢ[t] output |
| State Management | ✅ | L=1 with hₜ and Cₜ reset between samples |
| Performance Evaluation | ✅ | MSE_train=0.500, MSE_test=0.499 |
| Graphical Analysis | ✅ | 3 visualization files generated |

### Conceptual Takeaways Demonstrated

| Concept | Implementation |
|---------|---------------|
| **Stateless LSTM (L=1)** | `hidden_state=None` ensures reset |
| **Memory path (Cₜ)** | LSTM cell state maintains information |
| **Sequential Learning** | Demonstrated with L=1 architecture |
| **Evaluation Metrics** | MSE for train vs. test comparison |
| **Visualization** | Signal separation clearly shown |

## 🛠️ Troubleshooting

### Jupyter Kernel Crashes

**Solution:** Use the standalone Python script instead:
```bash
python train_lstm.py
```

### Out of Memory

**Solutions:**
- Reduce `BATCH_SIZE` (try 256 or 128)
- Reduce `HIDDEN_SIZE` (try 64)
- Close other applications

### Import Errors

**Check environment:**
```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
```

### OpenMP Library Conflict

If you see: `OMP: Error #15: Initializing libomp.dll...`

**Solution:** The visualization script automatically fixes this with:
```python
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
```

## 📚 Technical Details

### LSTM Gate Mechanics

| Gate | Function | Purpose |
|------|----------|---------|
| **Forget Gate** (fₜ) | `σ(Wf·[hₜ₋₁, xₜ] + bf)` | Controls information removal |
| **Input Gate** (iₜ) | `σ(Wi·[hₜ₋₁, xₜ] + bi)` | Determines new data entry |
| **Candidate** (C̃ₜ) | `tanh(Wc·[hₜ₋₁, xₜ] + bc)` | Proposes memory update |
| **Output Gate** (oₜ) | `σ(Wo·[hₜ₋₁, xₜ] + bo)` | Regulates output signal |
| **Cell State** (Cₜ) | `fₜ ⊙ Cₜ₋₁ + iₜ ⊙ C̃ₜ` | Carries long-term information |

All gates are automatically managed by PyTorch's `nn.LSTM`.

### Dataset Generation Strategy

Memory-efficient approach:
- Generate **100 mixed signals** per frequency
- Randomly sample **100 time points** from each signal
- Total: 100 × 100 = **10,000 samples per frequency**
- 4 frequencies × 10,000 = **40,000 total samples**

This reduces memory usage from ~100 GB to ~1 MB while maintaining diversity.

## 📊 Example Usage

### Training from Scratch

```python
from train_lstm import main
main()
```

### Loading Trained Model

```python
import torch
from train_lstm import FrequencyExtractionLSTM

# Load model
model = FrequencyExtractionLSTM(input_size=5, hidden_size=128, num_layers=2)
checkpoint = torch.load('lstm_frequency_extraction_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Make predictions
import numpy as np
mixed_signal_value = 0.523
frequency_selector = [0, 1, 0, 0]  # Select 3 Hz
input_vec = torch.tensor([mixed_signal_value] + frequency_selector).unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    prediction, _ = model(input_vec, hidden_state=None)
    print(f"Predicted sinusoid value: {prediction.item():.4f}")
```

## 🎓 Learning Outcomes

By completing this assignment, students demonstrate:

1. **LSTM Architecture Understanding**
   - Internal state management (hₜ, Cₜ)
   - Gate mechanics and gradient flow
   - Sequence vs. stateless operation

2. **Signal Processing with Neural Networks**
   - Frequency extraction from mixed signals
   - Denoising through pattern learning
   - Component separation

3. **Deep Learning Best Practices**
   - Dataset creation and management
   - Training loop implementation
   - Model evaluation and generalization
   - Hyperparameter tuning

4. **PyTorch Proficiency**
   - Custom dataset classes
   - LSTM model definition
   - Training and inference
   - Model checkpointing

## 📝 License

This project is for educational purposes as part of M.Sc. coursework.

## 👤 Author

Omry Tzabbar
M.Sc. Student
Course: LSTM Neural Networks
Instructor: Dr. Yoram Segal

## 🔗 Repository

https://github.com/OmryTzabbar1/LSTMFequencyExcraction

---

**⭐ If you found this helpful, please star the repository!**
