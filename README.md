# Stock Price Prediction: Energy Transfer (ET) - RNN Implementation

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.x-red.svg)](https://keras.io/)

## 📊 Project Overview

A comprehensive **Recurrent Neural Network (RNN)** implementation for predicting Energy Transfer (ET) stock prices. This project leverages advanced deep learning architectures including **LSTM**, **GRU**, and **Bidirectional RNNs** to forecast financial time series data with high accuracy.

### 🎯 Objectives

- Develop robust time series forecasting models for stock price prediction
- Compare performance of different RNN architectures (LSTM, GRU, Bidirectional)
- Implement proper financial data preprocessing and validation strategies
- Provide actionable insights for financial forecasting applications

## 🧠 Model Architectures

### 1. LSTM (Long Short-Term Memory)
```
Sequential Model:
├── LSTM(50 units, return_sequences=True)
├── Dropout(0.2)
├── LSTM(50 units)
├── Dropout(0.2)
├── Dense(25, activation='relu')
└── Dense(1)
```

### 2. GRU (Gated Recurrent Unit)
```
Sequential Model:
├── GRU(50 units, return_sequences=True)
├── Dropout(0.2)
├── GRU(50 units)
├── Dropout(0.2)
├── Dense(25, activation='relu')
└── Dense(1)
```

### 3. Bidirectional LSTM
```
Sequential Model:
├── Bidirectional(LSTM(50, return_sequences=True))
├── Dropout(0.2)
├── Bidirectional(LSTM(50))
├── Dropout(0.2)
├── Dense(25, activation='relu')
└── Dense(1)
```

## 📈 Dataset Information

- **Company**: Energy Transfer LP (ET)
- **Data Source**: Historical stock prices (CSV format)
- **Features**: Date, Open, High, Low, Close, Volume, Adjusted Close
- **Target Variable**: Close price
- **Train/Test Split**: Pre-2025 (training) | 2025+ (testing)
- **Time Window**: 60-day rolling window for temporal context

## 🔧 Technical Implementation

### Data Preprocessing Pipeline

1. **Loading & Parsing**
   - Read CSV with proper date parsing
   - Set Date as index for time series operations

2. **Feature Scaling**
   - MinMaxScaler normalization (0-1 range)
   - Prevents gradient vanishing in deep networks
   - Improves model convergence

3. **Sequence Generation**
   - Create 60-day lookback sequences
   - Maintain temporal order (crucial for financial data)
   - Generate input-output pairs for supervised learning

4. **Train/Test Split**
   - Chronological split (no random shuffling)
   - Preserves time series integrity
   - Avoids data leakage

## 🛠️ Technologies & Libraries

```python
# Deep Learning
tensorflow >= 2.0.0
keras >= 2.0.0

# Data Processing
numpy >= 1.19.0
pandas >= 1.2.0

# Visualization
matplotlib >= 3.3.0

# Preprocessing
scikit-learn >= 0.24.0
```

## 🚀 Getting Started

### Installation

```bash
# Clone the repository
git clone https://github.com/SaraVaez/stock-price-prediction-rnn.git
cd stock-price-prediction-rnn

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter notebook
jupyter notebook ET_Stock_Price_Prediction.ipynb
```

### Quick Start

```python
# Load and preprocess data
ET = pd.read_csv("ET.csv", index_col='Date', parse_dates=['Date'])

# Scale features
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(ET['Close'].values.reshape(-1, 1))

# Build LSTM model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])

# Train
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)
```

## 📊 Model Performance

### Evaluation Metrics

- **Mean Squared Error (MSE)**: Measures average squared prediction error
- **Root Mean Squared Error (RMSE)**: Interpretable error in same units as target
- **Mean Absolute Error (MAE)**: Average absolute prediction error
- **R² Score**: Proportion of variance explained by model

### Comparative Analysis

| Model | Training Time | MSE | RMSE | Complexity |
|-------|--------------|-----|------|------------|
| LSTM | Medium | ⭐⭐⭐ | ⭐⭐⭐ | High |
| GRU | Fast | ⭐⭐⭐ | ⭐⭐⭐ | Medium |
| Bidirectional LSTM | Slow | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Very High |

## 💡 Key Features

✅ **Financial Time Series Handling**: Proper chronological data splitting
✅ **Multiple Architectures**: Compare LSTM, GRU, and Bidirectional models
✅ **Regularization**: Dropout layers prevent overfitting
✅ **Comprehensive Visualization**: Training curves, predictions vs actuals
✅ **Production-Ready Code**: Modular, well-documented implementation
✅ **Performance Metrics**: Multiple evaluation criteria

## 🎓 Learning Outcomes

This project demonstrates mastery of:

- Advanced RNN architectures for sequential data
- Financial time series preprocessing techniques
- Proper validation strategies for temporal data
- Model comparison and selection criteria
- Deep learning best practices (dropout, normalization)
- Visualization of time series predictions

## 🔍 Key Insights

1. **Bidirectional LSTMs** capture both past and future context
2. **GRU models** train faster with comparable performance to LSTM
3. **60-day windows** provide optimal balance of context and computation
4. **Dropout regularization** critical for preventing memorization
5. **MinMax scaling** essential for RNN convergence

## 🔮 Future Improvements

- [ ] Implement attention mechanisms for better long-range dependencies
- [ ] Add technical indicators (RSI, MACD, Bollinger Bands)
- [ ] Multi-variate predictions using volume and other features
- [ ] Ensemble methods combining multiple models
- [ ] Hyperparameter optimization with Keras Tuner
- [ ] Real-time prediction API with Flask/FastAPI
- [ ] Deploy model with TensorFlow Serving

## 📁 Project Structure

```
stock-price-prediction-rnn/
│
├── ET_Stock_Price_Prediction.ipynb    # Main analysis notebook
├── README.md                           # Project documentation
├── requirements.txt                    # Dependencies
├── data/
│   └── ET.csv                         # Historical stock data
├── models/                            # Saved model weights
│   ├── lstm_model.h5
│   ├── gru_model.h5
│   └── bidirectional_lstm_model.h5
└── assets/                            # Visualizations
    ├── training_curves.png
    └── predictions.png
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Sara Vaez**

- GitHub: [@SaraVaez](https://github.com/SaraVaez)
- LinkedIn: [Sara Vaez](https://www.linkedin.com/in/saravaez)

## 🙏 Acknowledgments

- TensorFlow team for excellent deep learning framework
- Keras for high-level neural network API
- Financial data providers for open access to historical stock data
- Research community for advancing RNN architectures

## 📚 References

- [Understanding LSTM Networks](http://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [Time Series Forecasting with RNNs](https://www.tensorflow.org/tutorials/structured_data/time_series)
- [Financial Time Series Prediction](https://arxiv.org/abs/1810.01024)

---

⭐ **Star this repository** if you find it helpful! Your support motivates further development.
