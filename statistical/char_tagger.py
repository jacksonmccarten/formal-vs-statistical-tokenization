'''
Shared pieces of the character-level (byte-level) tagger used by train.py and
statistical_tokenization.py.

The tokenizer is framed as sequence labelling, like named-entity tagging in NLP:
every byte of the source file gets one label
    O          -> not part of a token (whitespace, comments)
    I          -> continues the token started by an earlier byte
    B-<type>   -> first byte of a token of clang kind <type> (e.g. B-identifier)
Bytes are used instead of characters because clang reports byte columns.
Line and column numbers are computed from the byte offsets, so the model never
has to count.
'''
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD_BYTE = 256   # embedding index used for padding (real bytes are 0-255)
O_LABEL = "O"
I_LABEL = "I"
IGNORE = -100    # label ignored by the loss


class CharTagger(nn.Module):
    def __init__(self, num_labels, embed_dim=64, hidden_dim=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(257, embed_dim, padding_idx=PAD_BYTE)
        # a small convolution looks at the bytes nearby (operators like "<<=" or "->")
        self.conv = nn.Conv1d(embed_dim, 2 * embed_dim, kernel_size=5, padding=2)
        # the bidirectional LSTM carries longer context (inside a string? inside a comment?)
        self.lstm = nn.LSTM(2 * embed_dim, hidden_dim, num_layers=num_layers,
                            bidirectional=True, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden_dim, num_labels)

    def forward(self, byte_ids, lengths):
        x = self.embed(byte_ids)                                # (batch, length, embed)
        x = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        # packing stops the backward LSTM from reading the padding
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        x, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(x, batch_first=True, total_length=byte_ids.shape[1])
        return self.out(self.dropout(x))                        # (batch, length, labels)


# Byte offset where every line starts (line 1 starts at offset 0).
def line_starts(source_bytes):
    starts = [0]
    for i, b in enumerate(source_bytes):
        if b == ord("\n"):
            starts.append(i + 1)
    return starts


# Parses one line of a tokenization file: <token>\t<lexeme>\t<line>\t<column>
# The lexeme itself may contain tabs (string literals), so it is everything in the middle.
def parse_token_line(token_line):
    fields = token_line.split("\t")
    return fields[0], "\t".join(fields[1:-2]), int(fields[-2]), int(fields[-1])


# Turns a list of predicted labels (strings, one per byte) into clang-style token lines.
def labels_to_tokens(source_bytes, labels, best_begin_labels):
    starts = line_starts(source_bytes)
    tokens = []          # [(type, start offset, end offset)]
    current = None
    for i, label in enumerate(labels):
        if label == O_LABEL:
            current = None
            continue
        if label == I_LABEL and current is not None:
            current[2] = i + 1
            continue
        # a B- label, or an I with no open token: start a new token
        token_type = label[2:] if label.startswith("B-") else best_begin_labels[i][2:]
        current = [token_type, i, i + 1]
        tokens.append(current)

    output = ""
    line = 0
    for token_type, start, end in tokens:
        while line + 1 < len(starts) and starts[line + 1] <= start:
            line += 1
        lexeme = source_bytes[start:end].decode("utf-8", errors="replace")
        output += f"{token_type}\t{lexeme}\t{line + 1}\t{start - starts[line] + 1}\n"
    return output


# Labels every byte of the file in one pass and turns the labels into token lines.
@torch.no_grad()  # no gradients needed, saves memory
def tokenize(model, source_bytes, label_names, device):
    if len(source_bytes) == 0:
        return ""
    byte_ids = torch.tensor([list(source_bytes)], device=device)
    logits = model(byte_ids, torch.tensor([len(source_bytes)]))[0]
    labels = [label_names[i] for i in logits.argmax(-1).tolist()]
    # if the model says "continue a token" where none is open, start one with the best B- label
    begin_ids = [i for i, name in enumerate(label_names) if name.startswith("B-")]
    best_begin = logits[:, begin_ids].argmax(-1).tolist()
    best_begin_labels = [label_names[begin_ids[i]] for i in best_begin]
    return labels_to_tokens(source_bytes, labels, best_begin_labels)
