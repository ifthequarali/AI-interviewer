import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import BertTokenizer, BertModel, BertConfig

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------- Dataset ---------
class BertTextPairDataset(Dataset):
    def __init__(self, df, data_dir, tokenizer, max_len=512):
        self.df = df
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        article_id = f"article_{row['id']:04d}"
        label = 0 if row.real_text_id == 1 else 1

        file1 = os.path.join(self.data_dir, article_id, "file_1.txt")
        file2 = os.path.join(self.data_dir, article_id, "file_2.txt")

        with open(file1, 'r', encoding='utf-8') as f:
            text1 = f.read()
        with open(file2, 'r', encoding='utf-8') as f:
            text2 = f.read()

        encoding = self.tokenizer(
            text1, text2,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label)
        }

# --------- BERT Classifier with Extra Layers and Dropout ---------
class BERTCrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        config = BertConfig.from_pretrained("bert-base-uncased", hidden_dropout_prob=0.3, attention_probs_dropout_prob=0.3)
        self.bert = BertModel.from_pretrained("bert-base-uncased", config=config)

        # Intermediate layers (fully connected)
        self.fc1 = nn.Linear(self.bert.config.hidden_size, 512)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)

        # Final classifier
        self.classifier = nn.Linear(256, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output

        x = self.fc1(pooled_output)
        x = torch.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = torch.relu(x)
        x = self.dropout2(x)

        return self.classifier(x)

# --------- Training + Evaluation ---------
def train_and_evaluate(data_path):
    df = pd.read_csv(os.path.join(data_path, "train.csv"))
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    train_df, val_df = train_test_split(df, test_size=20, random_state=42, stratify=df["real_text_id"])
    train_dataset = BertTextPairDataset(train_df, os.path.join(data_path, "train"), tokenizer)
    val_dataset = BertTextPairDataset(val_df, os.path.join(data_path, "train"), tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    model = BERTCrossEncoder().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc = 0
    patience = 2
    patience_counter = 0

    for epoch in range(10):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Epoch {epoch+1} - Training Loss: {total_loss:.4f}")

        # Evaluation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)

                outputs = model(input_ids, attention_mask)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        print(f"✅ Validation Accuracy (20 samples): {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), "model_bert_crossen.pt")
            print("✅ Model improved and saved.")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("⏹️ Early stopping triggered.")
                break

    print("✅ Best Model Weights saved to 'model_bert_crossen.pt'")
    model.load_state_dict(torch.load("model_bert_crossen.pt"))
    return model, tokenizer

# --------- Predict on Test Data ---------
def predict_and_generate_submission(model, tokenizer, data_path, output_file="model_bert_crossen_output.csv"):
    test_dir = os.path.join(data_path, "test")
    article_dirs = sorted(os.listdir(test_dir))
    predictions = []

    model.eval()
    with torch.no_grad():
        for idx, article_folder in tqdm(enumerate(article_dirs), total=len(article_dirs), desc="Predicting on test set"):
            file1_path = os.path.join(test_dir, article_folder, "file_1.txt")
            file2_path = os.path.join(test_dir, article_folder, "file_2.txt")

            with open(file1_path, "r", encoding="utf-8") as f:
                text1 = f.read()
            with open(file2_path, "r", encoding="utf-8") as f:
                text2 = f.read()

            encoding = tokenizer(
                text1, text2,
                return_tensors='pt',
                truncation=True,
                padding='max_length',
                max_length=512
            )

            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)

            output = model(input_ids, attention_mask)
            pred = torch.argmax(output, dim=1).item()
            real_text_id = 1 if pred == 0 else 2
            predictions.append({"id": idx, "real_text_id": real_text_id})

    pd.DataFrame(predictions).to_csv(output_file, index=False)
    print(f"✅ Submission file saved to: {output_file}")

# --------- Main ---------
if __name__ == "__main__":
    data_path = "fake-or-real-the-impostor-hunt/data"
    model, tokenizer = train_and_evaluate(data_path)
    predict_and_generate_submission(model, tokenizer, data_path)
