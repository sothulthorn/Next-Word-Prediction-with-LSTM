# Next Word Prediction with LSTM

A deep learning application that predicts the next word in a text sequence using an LSTM (Long Short-Term Memory) neural network trained on Shakespeare's _Hamlet_. The project includes a Streamlit web interface for interactive predictions.

## Demo

Enter a sequence of words and the model predicts the most likely next word:

```
Input:  "To be or not to"
Output: "be"
```

![Next Word Prediction with LSTM](./preview.png)

## Project Structure

```
next-word-prediction/
├── app.py                 # Streamlit web application
├── experiemnts.ipynb      # Jupyter notebook (training pipeline)
├── hamlet.txt             # Training data (Shakespeare's Hamlet)
├── next_word_lstm.h5      # Pre-trained LSTM model
├── tokenizer.pickle       # Serialized word tokenizer
├── requirements.txt       # Python dependencies
└── .gitignore
```

## Model Architecture

```
Embedding (4,818 vocab x 100 dim)
    -> LSTM (150 units, return_sequences=True)
    -> Dropout (0.2)
    -> LSTM (100 units)
    -> Dense (4,818 units, softmax)
```

- **Vocabulary size:** 4,818 unique words
- **Max sequence length:** 14 tokens
- **Trainable parameters:** ~1.2M
- **Training:** Adam optimizer, categorical crossentropy, early stopping (patience=3)

## Setup

### Prerequisites

- Python 3.x

### Installation

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/Scripts/activate   # Windows
# source .venv/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

## Training

The full training pipeline is documented in `experiemnts.ipynb`, which covers:

1. **Data collection** - Downloads Hamlet via NLTK
2. **Preprocessing** - Tokenization, n-gram sequence generation, padding
3. **Model training** - LSTM and GRU architectures with early stopping
4. **Evaluation** - Predictions on sample Hamlet quotes

The pre-trained model (`next_word_lstm.h5`) and tokenizer (`tokenizer.pickle`) are included, so retraining is not required to use the app.

## Technologies

- **TensorFlow / Keras** - Model training and inference
- **Streamlit** - Web interface
- **NLTK** - Text data and preprocessing
- **NumPy** - Numerical operations
