'''
Trains a pretrained code model to output the clang tokenization of C code.

usage: python3 statistical/train.py
'''
import random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B"
SOURCE_DIR = "corpus/training/preprocessed_data"
TOKEN_DIR = "corpus/training/clang_tokenization"
TOKEN_SUFFIX = "_clang_tokenization.txt"
SAVE_DIR = "statistical/checkpoint"
CHUNK_LINES = 40
# limit tokens generated to reduce memory usage
MAX_LENGTH = 4096
EPOCHS = 3
LEARNING_RATE = 2e-5

# Pairs each source file with its clang tokenization
def load_pairs(source_dir, token_dir):
    pairs = []
    for source_path in sorted(Path(source_dir).glob("*.c")):
        token_path = Path(token_dir) / (source_path.stem + TOKEN_SUFFIX)
        if token_path.exists():
            pairs.append((source_path.read_text(errors="replace"), token_path.read_text(errors="replace")))
    if len(pairs) == 0:
        raise SystemExit(f"No matching files found in {source_dir} and {token_dir}")
    print(f"Loaded {len(pairs)} file pairs")
    return pairs

# Splits source code into smaller windows of lines.
# Each line in the prompt starts with its line number so the model can copy it.
def split_into_chunks(source):
    lines = source.split("\n")
    chunks = []
    for start in range(0, len(lines), CHUNK_LINES):
        window = lines[start:start + CHUNK_LINES]
        if all(line.strip() == "" for line in window):
            continue  # nothing to tokenize
        first_line = start + 1
        last_line = start + len(window)
        prompt = "### C\n"
        for line_number, line in enumerate(window, start=first_line):
            prompt += f"{line_number}|{line}\n"
        prompt += "### TOKENS\n"
        chunks.append((first_line, last_line, prompt))
    return chunks

# Returns the token lines whose starting line is between first_line and last_line.
def tokens_in_range(token_text, first_line, last_line):
    target = ""
    for token_line in token_text.splitlines():
        if token_line.strip() == "":
            continue
        line_number = int(token_line.split("\t")[-2])  # <token> <lexeme> <line> <column>
        if first_line <= line_number <= last_line:
            target += token_line + "\n"
    return target

# Turns every chunk into model token IDs and labels.
def build_examples(pairs, tokenizer):
    examples = []
    skipped = 0
    for source, token_text in pairs:
        for first_line, last_line, prompt in split_into_chunks(source):
            target = tokens_in_range(token_text, first_line, last_line)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            # the end-of-sequence token teaches the model when to stop
            target_ids = tokenizer(target, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
            if len(prompt_ids) + len(target_ids) > MAX_LENGTH:
                skipped += 1
                continue
            input_ids = prompt_ids + target_ids
            # -100 tells the loss to ignore the prompt, so the model is only graded on the tokenization
            labels = [-100] * len(prompt_ids) + target_ids
            examples.append((input_ids, labels))
    print(f"Built {len(examples)} training examples ({skipped} skipped as too long)")
    return examples

def main():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(device)
    model.config.use_cache = False 
    model.gradient_checkpointing_enable()   
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    examples = build_examples(load_pairs(SOURCE_DIR, TOKEN_DIR), tokenizer)

    random.seed(0)
    model.train()
    for epoch in range(EPOCHS):
        random.shuffle(examples)
        total_loss = 0
        for step, (input_ids, labels) in enumerate(examples, start=1):
            # wrap in [] to make a batch of one example
            input_ids = torch.tensor([input_ids], device=device)
            labels = torch.tensor([labels], device=device)

            loss = model(input_ids=input_ids, labels=labels).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}/{len(examples)} average loss {total_loss / step:.4f}")

        print(f"epoch {epoch + 1} done, average loss {total_loss / len(examples):.4f}")
        model.save_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        print(f"Saved model to {SAVE_DIR}")

if __name__ == "__main__":
    main()