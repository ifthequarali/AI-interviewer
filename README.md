# Real vs Impostor Detection

This repository contains code and experiments for the Kaggle competition: Fake or Real — The Impostor Hunt in Texts, where the task is to determine the real article between two text candidates.

We implement and evaluate multiple deep learning models for text pair classification, and finally ensemble their predictions to achieve improved accuracy.
# 📂 Project Structure
```
├── data/                      # Training and test datasets
├── model_bert_crossen.py      
├── bert_crossen_testing.py    
├── lstm_model.py              # LSTM-based text pair classifier
├── outputs/                   # Folder containing model predictions (.csv)
│   ├── model_bert_crossen_output.csv
│   ├── lstm_model_output.csv
│   └── bert_crossen_testing_output.csv
└── README.md
```
## 🧠 Models
1. BERT Cross-Encoder (model_bert_crossen.py)

Fine-tunes a pre-trained BERT model to classify which text is real.

Takes both candidate texts as input and outputs probabilities.

Training script saves model checkpoints and logs.

2. BERT Testing (bert_crossen_testing.py)

Loads the trained BERT cross-encoder model.

Runs inference on the validation/test set.

Saves predictions as .csv for ensembling.

3. LSTM Model (lstm_model.py)

Implements an LSTM-based architecture for text pair classification.

Embedding + BiLSTM layers extract features from candidate texts.

Outputs predictions saved in .csv.

## ⚙️ Workflow

1) Preprocessing

Clean and tokenize raw text data.

Prepare input pairs (article_1, article_2) with labels indicating the real one.

2) Training Models
   ```
   python model_bert_crossen.py
   python lstm_model.py
   python bert_crossen_testing.py
3) Ensembling Predictions

Individual model predictions are stored as .csv files in outputs/.This is done using the script ensembling_3_models.py
```
python ensembling_3_models.py
```
Predictions are averaged or majority-voted to generate final_ensemble_submission.csv.
## 📊 Evaluation

Metrics: Accuracy, F1-score

Ensemble predictions consistently outperform individual models by reducing variance and improving stability.

## 🚀 Future Improvements

Experiment with more transformer architectures (e.g., RoBERTa, DeBERTa).

Use weighted ensembling instead of simple averaging.

Incorporate adversarial training or contrastive learning for robust text pair classification.

   



