'''
Trains a byte-level tagger (see char_tagger.py) to reproduce clang's tokenization of C code.

usage: python3 statistical/train.py [--epochs N] [--val-files K]

Some training files (--val-files) are held out to measure progress; the checkpoint with
the best held-out score is saved. Use --val-files 0 to train on every file.
'''
import argparse
import random
import sys
from pathlib import Path
import torch
from torch import nn

from char_tagger import CharTagger, PAD_BYTE, O_LABEL, I_LABEL, IGNORE, \
    line_starts, parse_token_line, tokenize

TOKEN_SUFFIX = "_clang_tokenization.txt"
SAVE_PATH = Path(__file__).parent / "checkpoint" / "char_tagger.pt"
CROP_BYTES = 2048   # training examples are whole lines totalling about this many bytes


# Pairs each source file (as bytes) with its clang tokenization.
def load_pairs(source_dir, token_dir):
    pairs = []
    for source_path in sorted(Path(source_dir).glob("*.c")):
        token_path = Path(token_dir) / (source_path.stem + TOKEN_SUFFIX)
        if token_path.exists():
            pairs.append((source_path.name, source_path.read_bytes(),
                          token_path.read_text(encoding="utf-8", errors="replace")))
    if len(pairs) == 0:
        raise SystemExit(f"No matching files found in {source_dir} and {token_dir}")
    return pairs


# Gives every byte of the file a label: O, I, or B-<type>.
# Returns the labels, plus how many clang tokens did not line up with the source bytes.
def label_bytes(source_bytes, token_text):
    starts = line_starts(source_bytes)
    labels = [O_LABEL] * len(source_bytes)
    mismatched = 0
    for token_line in token_text.splitlines():
        if token_line.strip() == "":
            continue
        token_type, lexeme, line, column = parse_token_line(token_line)
        start = starts[line - 1] + column - 1
        lexeme_bytes = lexeme.encode("utf-8")
        end = start + len(lexeme_bytes)
        if source_bytes[start:end] != lexeme_bytes:
            # e.g. a token split by a backslash-newline; don't train on it
            mismatched += 1
            labels[start] = None
            continue
        labels[start] = "B-" + token_type
        for i in range(start + 1, end):
            labels[i] = I_LABEL
    return labels, mismatched


# Splits a file into crops of whole lines, starting from a random line so the
# crop boundaries move every epoch.
def make_crops(byte_ids, label_ids, starts):
    crops = []
    first = random.randrange(len(starts))
    begin = 0 if first == 0 else starts[first]
    if begin > 0:
        crops.append((0, begin))
    for s in starts[first + 1:] + [len(byte_ids)]:
        if s - begin >= CROP_BYTES:
            crops.append((begin, s))
            begin = s
    if begin < len(byte_ids):
        crops.append((begin, len(byte_ids)))
    return [(byte_ids[a:b], label_ids[a:b]) for a, b in crops if b > a]


def make_batch(examples, device):
    longest = max(len(b) for b, _ in examples)
    byte_ids = torch.full((len(examples), longest), PAD_BYTE, dtype=torch.long)
    label_ids = torch.full((len(examples), longest), IGNORE, dtype=torch.long)
    for row, (b, l) in enumerate(examples):
        byte_ids[row, :len(b)] = torch.tensor(b)
        label_ids[row, :len(l)] = torch.tensor(l)
    lengths = torch.tensor([len(b) for b, _ in examples])
    return byte_ids.to(device), label_ids.to(device), lengths


# Tokenizes whole held-out files and compares to clang: a token counts as correct
# only if type, lexeme, line and column all match.
@torch.no_grad()
def evaluate(model, val_files, label_names, device):
    model.eval()
    correct = predicted = reference = 0
    for source_bytes, token_text in val_files:
        output = tokenize(model, source_bytes, label_names, device)
        out_set = set(output.splitlines())
        ref_set = set(line for line in token_text.splitlines() if line.strip() != "")
        correct += len(out_set & ref_set)
        predicted += len(out_set)
        reference += len(ref_set)
    model.train()
    if correct == 0:
        return 0.0
    precision, recall = correct / predicted, correct / reference
    return 2 * precision * recall / (precision + recall)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="corpus/training/preprocessed_data")
    parser.add_argument("--tokens", default="corpus/training/clang_tokenization")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--val-files", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = load_pairs(args.data, args.tokens)
    labelled = []
    total_mismatched = 0
    for name, source_bytes, token_text in pairs:
        labels, mismatched = label_bytes(source_bytes, token_text)
        if mismatched:
            print(f"warning: {mismatched} tokens in {name} did not match the source bytes")
        total_mismatched += mismatched
        labelled.append((name, source_bytes, token_text, labels))

    label_names = [O_LABEL, I_LABEL] + sorted(
        {l for *_, labels in labelled for l in labels if l and l.startswith("B-")})
    label_index = {name: i for i, name in enumerate(label_names)}
    print(f"Loaded {len(pairs)} files, {sum(len(p[1]) for p in pairs)} bytes, "
          f"{len(label_names) - 2} token types")

    random.shuffle(labelled)
    val = labelled[:args.val_files]
    train = labelled[args.val_files:]
    print(f"Training on {len(train)} files, validating on {len(val)}: "
          f"{', '.join(v[0] for v in val) or 'none'}")

    train_files = [(list(src), [IGNORE if l is None else label_index[l] for l in labels],
                    line_starts(src)) for _, src, _, labels in train]
    val_files = [(src, tokens) for _, src, tokens, _ in val]

    model_config = {"num_labels": len(label_names)}
    model = CharTagger(**model_config).to(device)
    print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)

    # estimate the number of steps for the learning-rate schedule
    crops_per_epoch = sum(len(make_crops(b, l, s)) for b, l, s in train_files)
    total_steps = args.epochs * ((crops_per_epoch + args.batch_size - 1) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                    total_steps=total_steps + args.epochs)

    def save(note):
        SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "label_names": label_names,
                    "config": model_config}, SAVE_PATH)
        print(f"Saved model to {SAVE_PATH} ({note})")

    best_f1 = -1.0
    model.train()
    for epoch in range(1, args.epochs + 1):
        examples = [c for b, l, s in train_files for c in make_crops(b, l, s)]
        random.shuffle(examples)
        total_loss = 0.0
        steps = 0
        for i in range(0, len(examples), args.batch_size):
            byte_ids, label_ids, lengths = make_batch(examples[i:i + args.batch_size], device)
            logits = model(byte_ids, lengths)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), label_ids.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            total_loss += loss.item()
            steps += 1

        message = f"epoch {epoch}/{args.epochs} loss {total_loss / steps:.4f}"
        if val and (epoch % 5 == 0 or epoch == args.epochs):
            f1 = evaluate(model, val_files, label_names, device)
            message += f"  held-out token F1 {f1:.4f}"
            print(message)
            if f1 > best_f1:
                best_f1 = f1
                save(f"best held-out F1 {f1:.4f}")
        else:
            print(message)

    if not val:
        save("final epoch")
    else:
        print(f"Best held-out token F1: {best_f1:.4f}")
    if total_mismatched:
        print(f"{total_mismatched} clang tokens were skipped because they did not match the source")


if __name__ == "__main__":
    sys.exit(main())
