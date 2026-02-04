# Model Cards

This document provides detailed information about the trained models in the Renewable Energy Forecasting system.

## TensorFlow Models

### LSTM Forecaster

**Architecture:**
- Multi-layer LSTM with dropout regularization
- Dense layers for output projection
- Sequence-to-sequence forecasting

**Hyperparameters:**
- LSTM units: [128, 64]
- Dropout rate: 0.2
- Learning rate: 0.001
- Optimizer: Adam

**Performance:**
- Target Accuracy: 89%+
- Inference Latency: <500ms
- Model Size: ~2MB

**Use Cases:**
- General-purpose energy forecasting
- Facilities with stable patterns
- Real-time prediction requirements

**Limitations:**
- May struggle with very long-term dependencies
- Requires sufficient historical data

### GRU Forecaster

**Architecture:**
- GRU layers with attention mechanism
- Multi-head attention for feature extraction
- Dense output layers

**Performance:**
- Similar to LSTM but faster training
- Better for sequences with varying importance

**Use Cases:**
- When training speed is important
- Sequences with attention patterns

### Hybrid CNN-LSTM Forecaster

**Architecture:**
- 1D CNN layers for feature extraction
- LSTM layers for temporal modeling
- Combined architecture

**Performance:**
- Best for capturing local and temporal patterns
- Slightly larger model size

## PyTorch Models

### Transformer Forecaster

**Architecture:**
- Multi-head self-attention mechanism
- Positional encoding
- Encoder-only transformer

**Hyperparameters:**
- d_model: 128
- nhead: 8
- num_layers: 4
- dim_feedforward: 512

**Performance:**
- Excellent for long-range dependencies
- Parallelizable training
- State-of-the-art results

**Use Cases:**
- Complex temporal patterns
- Multi-facility scenarios
- Research and experimentation

### Attention LSTM

**Architecture:**
- LSTM with self-attention
- Multi-head attention mechanism
- Hybrid approach

**Performance:**
- Combines LSTM stability with attention flexibility
- Good balance of performance and interpretability

## Model Selection Guide

| Scenario | Recommended Model |
|----------|------------------|
| Production deployment | TensorFlow LSTM |
| Research/experimentation | PyTorch Transformer |
| Fast training needed | GRU Forecaster |
| Complex patterns | Hybrid CNN-LSTM |
| Interpretability needed | Attention LSTM |

## Training Data Requirements

- Minimum: 1 year of hourly data
- Recommended: 2+ years of 15-minute data
- Features: 20+ sensor readings
- Facilities: 1-12 facilities supported

## Model Evaluation Metrics

- **MAE (Mean Absolute Error)**: Primary loss metric
- **RMSE (Root Mean Squared Error)**: Penalizes large errors
- **R² Score**: Coefficient of determination
- **Accuracy**: 1 - (normalized MAE)
- **MAPE**: Mean Absolute Percentage Error

## Deployment Considerations

- Models are saved in H5 (TensorFlow) and PT (PyTorch) formats
- Model size: 1-5 MB per model
- Inference time: 50-500ms depending on hardware
- Memory requirements: ~100MB per model

## Version History

- v1.0.0: Initial release with LSTM, GRU, Transformer models
- Future: Ensemble models, transfer learning support
