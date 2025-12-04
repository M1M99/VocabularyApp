import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


pair_data = [
  ("i live here", "men burada yasayiram"),
  ("you are strong", "sen guclusen"),
  ("you live here", "sen burada yasayirsan"),
  ("you play game", "sen oyun oynayirsan"),
  ("you love here", "sen burani sevirsen"),
  ("she lives strong", "o guclu yasayir"),
  ("she is strong", "o gucludur"),
  ("i love programming", "men proqramlasdirmagi sevirəm"),
  ("we live here", "biz burada yasayiriq"),
  ("they love there", "onlar orani sevir"),
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_vocab(sentences):
    word2idx = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
    idx2word = {idx: tok for tok, idx in word2idx.items()}
    idx = 4

    for sent in sentences:
        for w in sent.split():
            if w not in word2idx:
                word2idx[w] = idx
                idx2word[idx] = w
                idx += 1
    return word2idx, idx2word

src_sentences = [src for src, _ in pair_data]
tgt_sentences = [tgt for _, tgt in pair_data]

src_word2idx, src_idx2word = build_vocab(src_sentences)
tgt_word2idx, tgt_idx2word = build_vocab(tgt_sentences)

SRC_VOCAB_SIZE = len(src_word2idx)
TGT_VOCAB_SIZE = len(tgt_word2idx)

PAD_IDX = tgt_word2idx["<pad>"]
SOS_IDX = tgt_word2idx["<sos>"]
EOS_IDX = tgt_word2idx["<eos>"]

def encode_src(sent):
    return [src_word2idx.get(w, src_word2idx["<unk>"]) for w in sent.split()]

def encode_tgt(sent):
    ids = [SOS_IDX]
    ids += [tgt_word2idx.get(w, tgt_word2idx["<unk>"]) for w in sent.split()]
    ids.append(EOS_IDX)
    return ids

encoded_pairs = [(encode_src(src), encode_tgt(tgt)) for src, tgt in pair_data]

max_src_len = max(len(s) for s, _ in encoded_pairs)
max_tgt_len = max(len(t) for _, t in encoded_pairs)

def pad_seq(seq, max_len, pad_value=0):
    return seq + [pad_value] * (max_len - len(seq))

class ToyDataset(torch.utils.data.Dataset):
    def __init__(self, pairs):
        self.data = []
        for src, tgt in pairs:
            src_p = pad_seq(src, max_src_len, pad_value=src_word2idx["<pad>"])
            tgt_p = pad_seq(tgt, max_tgt_len, pad_value=PAD_IDX)

            self.data.append((
                torch.tensor(src_p, dtype=torch.long),
                torch.tensor(tgt_p, dtype=torch.long),
            ))

    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

dataset = ToyDataset(encoded_pairs)
loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)

class Encoder(nn.Module):
    def __init__(self, in_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(in_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)

    def forward(self, src):
        emb = self.embedding(src)
        _, hidden = self.rnn(emb)
        return hidden

class Decoder(nn.Module):
    def __init__(self, out_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(out_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
        self.fc = nn.Linear(hid_dim, out_dim)

    def forward(self, token, hidden):
        token = token.unsqueeze(1)
        emb = self.embedding(token)
        out, hidden = self.rnn(emb, hidden)
        logits = self.fc(out.squeeze(1))
        return logits, hidden

class Seq2Seq(nn.Module):
    def __init__(self, enc, dec):
        super().__init__()
        self.encoder = enc
        self.decoder = dec

    def forward(self, src, tgt, teacher_ratio=0.6):
        batch, tgt_len = tgt.shape
        vocab = TGT_VOCAB_SIZE

        outputs = torch.zeros(batch, tgt_len, vocab).to(device)

        hidden = self.encoder(src)
        token = tgt[:, 0]
        for t in range(1, tgt_len):
            out, hidden = self.decoder(token, hidden)
            outputs[:, t] = out

            teacher = torch.rand(1).item() < teacher_ratio
            token = tgt[:, t] if teacher else out.argmax(1)
        return outputs

EMB = 32
HID = 64

encoder = Encoder(SRC_VOCAB_SIZE, EMB, HID).to(device)
decoder = Decoder(TGT_VOCAB_SIZE, EMB, HID).to(device)
model = Seq2Seq(encoder, decoder).to(device)

optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

EPOCHS = 300

for _ in range(EPOCHS):
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad()

        out = model(src, tgt)
        out_dim = out.shape[-1]

        out = out[:, 1:].reshape(-1, out_dim)
        true = tgt[:, 1:].reshape(-1)

        loss = criterion(out, true)
        loss.backward()
        optimizer.step()

def translate_sentence(sentence, max_len=20):
    model.eval()
    with torch.no_grad():
        ids = encode_src(sentence)
        padded = pad_seq(ids, max_src_len, src_word2idx["<pad>"])
        src = torch.tensor(padded).unsqueeze(0).to(device)

        hidden = model.encoder(src)
        token = torch.tensor([SOS_IDX]).to(device)
        result = []

        for _ in range(max_len):
            out, hidden = model.decoder(token, hidden)
            top = out.argmax(1).item()

            if top == EOS_IDX: break
            result.append(top)
            token = torch.tensor([top]).to(device)

    return " ".join(tgt_idx2word[i] for i in result)


def train_single_pair(src_sentence, tgt_sentence, epochs=50):
    global pair_data, model, optimizer, criterion, encoded_pairs

    pair_data.append((src_sentence, tgt_sentence))

    src_sentences = [src for src, _ in pair_data]
    tgt_sentences = [tgt for _, tgt in pair_data]

    src_word2idx, src_idx2word = build_vocab(src_sentences)
    tgt_word2idx, tgt_idx2word = build_vocab(tgt_sentences)

    encoded_pairs = [(encode_src(src), encode_tgt(tgt)) for src, tgt in pair_data]

    encoder = Encoder(SRC_VOCAB_SIZE, EMB, HID).to(device)
    decoder = Decoder(TGT_VOCAB_SIZE, EMB, HID).to(device)
    model = Seq2Seq(encoder, decoder).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    dataset = ToyDataset(encoded_pairs)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    for _ in range(epochs):
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()

            out = model(src, tgt)
            out_dim = out.shape[-1]

            out = out[:, 1:].reshape(-1, out_dim)
            true = tgt[:, 1:].reshape(-1)

            loss = criterion(out, true)
            loss.backward()
            optimizer.step()

