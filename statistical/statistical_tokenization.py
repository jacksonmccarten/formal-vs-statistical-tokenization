'''
Saves the statistical tokenization of input.c into output.txt in the form
<token> <lexeme> <starting line> <starting column>
 
usage: python3 statistical_tokenization.py input.c output.txt
'''
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
 
MODEL_DIR = Path(__file__).parent / "checkpoint"  
# must match train.py
CHUNK_LINES = 40         
MAX_NEW_TOKENS = 3072    

# Splits source code into smaller windows of lines.
# Each line in the prompt starts with its line number so the model can copy it.
def split_into_chunks(source):
    lines = source.split("\n")
    chunks = []
    for start in range(0, len(lines), CHUNK_LINES):
        window = lines[start:start + CHUNK_LINES]
        if all(line.strip() == "" for line in window):
            continue
        first_line = start + 1
        last_line = start + len(window)
        prompt = "### C\n"
        for line_number, line in enumerate(window, start=first_line):
            prompt += f"{line_number}|{line}\n"
        prompt += "### TOKENS\n"
        chunks.append((first_line, last_line, prompt))
    return chunks

# Runs the model on each chunk of the file and joins the outputs into one tokenization.
@torch.no_grad()
def get_statistical_tokenization(source, model, tokenizer, device):
    output = ""
    for first_line, last_line, prompt in split_into_chunks(source):
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        generated = model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_ids = generated[0][prompt_ids.shape[1]:]  # drop the prompt, keep only the answer
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        if not text.endswith("\n"):
            text += "\n"
        output += text
    return output
 
 
def main():
    if len(sys.argv) != 3:
        print("error must be called in form:\npython3 statistical_tokenization.py input.c output.txt")
        sys.exit(1)
 
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
 
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR).to(device)
    model.eval()
 
    with open(sys.argv[1], "r", errors="replace") as input_file:
        source = input_file.read()
 
    output = get_statistical_tokenization(source, model, tokenizer, device)
 
    with open(sys.argv[2], "w") as output_file:
        output_file.write(output)
    print(f"Statistical tokenization saved to {sys.argv[2]}")
 
 
if __name__ == "__main__":
    main()