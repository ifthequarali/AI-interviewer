import os
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import pandas as pd
from tqdm import tqdm

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------- Simple Tokenizer (No NLTK) ---------
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

# --------- Dataset ---------
class TextPairDataset(Dataset):
    def __init__(self, df, data_dir, word2idx, max_len=300):
        self.df = df
        self.data_dir = data_dir
        self.word2idx = word2idx
        self.max_len = max_len

    def encode_text(self, text):
        tokens = tokenize(text)
        idxs = [self.word2idx.get(token, self.word2idx["<UNK>"]) for token in tokens]
        if len(idxs) < self.max_len:
            idxs += [self.word2idx["<PAD>"]] * (self.max_len - len(idxs))
        return idxs[:self.max_len]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        article_id = f"article_{row['id']:04d}"
        label = 0 if row.real_text_id == 1 else 1

        file1 = os.path.join(self.data_dir, article_id, "file_1.txt")
        file2 = os.path.join(self.data_dir, article_id, "file_2.txt")

        with open(file1, 'r', encoding='utf-8') as f:
            text1 = self.encode_text(f.read())
        with open(file2, 'r', encoding='utf-8') as f:
            text2 = self.encode_text(f.read())

        return torch.tensor([text1, text2], dtype=torch.long), torch.tensor(label)

# --------- Build Vocabulary ---------
def build_vocab(df, data_dir, max_vocab=10000):
    counter = Counter()
    for article_idx in tqdm(df['id'], desc="Building Vocabulary"):
        article_id = f"article_{article_idx:04d}"
        for i in [1, 2]:
            file_path = os.path.join(data_dir, article_id, f"file_{i}.txt")
            if not os.path.exists(file_path):
                continue
            with open(file_path, 'r', encoding='utf-8') as f:
                tokens = tokenize(f.read())
                counter.update(tokens)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, (word, _) in enumerate(counter.most_common(max_vocab - 2), start=2):
        vocab[word] = i
    return vocab

# --------- LSTM Classifier ---------
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(2 * hidden_dim, 2)

    def encode(self, x):
        emb = self.embedding(x)
        _, (h, _) = self.lstm(emb)
        return h[-1]

    def forward(self, x):
        x1, x2 = x[:, 0, :], x[:, 1, :]
        h1 = self.encode(x1)
        h2 = self.encode(x2)
        combined = torch.cat([h1, h2], dim=1)
        return self.fc(combined)

# --------- Training ---------
def train_model(data_path):
    train_df = pd.read_csv(os.path.join(data_path, "train.csv"))
    vocab = build_vocab(train_df, os.path.join(data_path, "train"))

    dataset = TextPairDataset(train_df, os.path.join(data_path, "train"), vocab)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = LSTMClassifier(vocab_size=len(vocab)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(25):
        total_loss = 0
        for batch in tqdm(loader, desc=f"Epoch {epoch+1}"):
            x, y = batch
            x, y = x.to(device), y.to(device)

            pred = model(x)
            loss = loss_fn(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Epoch {epoch+1} - Loss: {total_loss:.4f}")

    return model, vocab

# --------- Test Prediction & Submission ---------
def predict_and_generate_submission(model, vocab, data_path, output_file="lstm_output.csv"):
    test_dir = os.path.join(data_path, "test")
    article_dirs = sorted(os.listdir(test_dir))
    
    predictions = []

    model.eval()
    with torch.no_grad():
        for idx, article_folder in tqdm(enumerate(article_dirs), total=len(article_dirs), desc="Predicting"):
            file1_path = os.path.join(test_dir, article_folder, "file_1.txt")
            file2_path = os.path.join(test_dir, article_folder, "file_2.txt")

            with open(file1_path, "r", encoding="utf-8") as f:
                tokens1 = tokenize(f.read())
            with open(file2_path, "r", encoding="utf-8") as f:
                tokens2 = tokenize(f.read())

            def encode(tokens, max_len=300):
                idxs = [vocab.get(token, vocab["<UNK>"]) for token in tokens]
                if len(idxs) < max_len:
                    idxs += [vocab["<PAD>"]] * (max_len - len(idxs))
                return idxs[:max_len]

            input1 = encode(tokens1)
            input2 = encode(tokens2)

            x = torch.tensor([[input1, input2]], dtype=torch.long).to(device)
            output = model(x)
            pred = torch.argmax(output, dim=1).item()

            # pred = 0 ⇒ file_1 is real (1), pred = 1 ⇒ file_2 is real (2)
            real_text_id = 1 if pred == 0 else 2

            predictions.append({"id": idx, "real_text_id": real_text_id})

    # Save submission file
    sub_df = pd.DataFrame(predictions)
    sub_df.to_csv(output_file, index=False)
    print(f"✅ Submission file saved to: {output_file}")

if __name__ == "__main__":
    data_path = "fake-or-real-the-impostor-hunt/data"
    model, word2idx = train_model(data_path)
    predict_and_generate_submission(model, word2idx, data_path)

torch.save(model.state_dict(), "lstm_model.pt")








