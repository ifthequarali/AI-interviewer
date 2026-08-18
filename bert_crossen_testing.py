import os
import re
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import BertTokenizer, BertModel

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

# --------- BERT Classifier with Dropout ---------
class BERTCrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        dropped = self.dropout(pooled_output)
        return self.classifier(dropped)

# --------- Training ---------
def train_model(train_loader, val_loader, tokenizer):
    model = BERTCrossEncoder().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = nn.CrossEntropyLoss()
    
    # Training Loop
    model.train()
    for epoch in range(5):
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} (Training)"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        # Evaluation on validation set after each epoch
        evaluate_model(model, val_loader)
        print(f"Epoch {epoch+1} - Training Loss: {total_loss:.4f}")

    return model

def evaluate_model(model, val_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating on validation set"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    print(f"✅ Validation Accuracy: {accuracy:.4f} ({correct}/{total})")
    model.train()

# --------- Prediction & Submission ---------
def predict_and_generate_submission(model, tokenizer, data_path, output_file="bert_crossen_testing_output.csv"):
    test_dir = os.path.join(data_path, "test")
    article_dirs = sorted(os.listdir(test_dir))
    
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for article_folder in tqdm(article_dirs, desc="Generating Submission"):
            # Extract ID from folder name (e.g., 'article_0000' -> 0)
            article_id = int(article_folder.split('_')[1])
            
            file1_path = os.path.join(test_dir, article_folder, "file_1.txt")
            file2_path = os.path.join(test_dir, article_folder, "file_2.txt")

            with open(file1_path, "r", encoding="utf-8") as f:
                text1 = f.read()
            with open(file2_path, "r", encoding="utf-8") as f:
                text2 = f.read()

            encoding = tokenizer(
                text1, text2,
                padding='max_length',
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(device)
            
            outputs = model(
                input_ids=encoding['input_ids'],
                attention_mask=encoding['attention_mask']
            )
            
            pred = torch.argmax(outputs, dim=1).item()
            
            # pred = 0 ⇒ file_1 is real (label 1), pred = 1 ⇒ file_2 is real (label 2)
            real_text_id = 1 if pred == 0 else 2
            
            predictions.append({"id": article_id, "real_text_id": real_text_id})

    # Save submission file
    sub_df = pd.DataFrame(predictions)
    sub_df.to_csv(output_file, index=False)
    print(f"\n✅ Submission file saved to: {output_file}")
    
# --------- Main Execution ---------
if __name__ == "__main__":
    data_path = "fake-or-real-the-impostor-hunt/data"
    
    # Load and split data
    df = pd.read_csv(os.path.join(data_path, "train.csv"))
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    train_df, val_df = train_test_split(df, test_size=20, random_state=42, stratify=df["real_text_id"])
    
    # Create datasets and data loaders
    train_dataset = BertTextPairDataset(train_df, os.path.join(data_path, "train"), tokenizer)
    val_dataset = BertTextPairDataset(val_df, os.path.join(data_path, "train"), tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    
    # Train the model
    trained_model = train_model(train_loader, val_loader, tokenizer)
    
    # Generate final submission file
    predict_and_generate_submission(trained_model, tokenizer, data_path)
    
    # Optional: Save the trained model's state for later use
    torch.save(trained_model.state_dict(), "bert_crossen_testing.pt")