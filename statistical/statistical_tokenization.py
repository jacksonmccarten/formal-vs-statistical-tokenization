'''
Saves the statistical (trained byte-level tagger) tokenization of input.c into output.txt in the form
<token> <lexeme> <starting line> <starting column>

usage: python3 statistical_tokenization.py input.c output.txt
'''
import sys
from pathlib import Path
import torch

from char_tagger import CharTagger, tokenize

MODEL_PATH = Path(__file__).parent / "checkpoint" / "char_tagger.pt"  # where train.py saved the model


def main():
    if len(sys.argv) != 3:
        print("error must be called in form:\npython3 statistical_tokenization.py input.c output.txt")
        sys.exit(1)

    # a small LSTM on one file is fast on the CPU, and skips the GPU start-up cost
    device = "cpu"
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = CharTagger(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with open(sys.argv[1], "rb") as input_file:
        source_bytes = input_file.read()

    output = tokenize(model, source_bytes, checkpoint["label_names"], device)

    with open(sys.argv[2], "w", encoding="utf-8") as output_file:
        output_file.write(output)
    print(f"Statistical tokenization saved to {sys.argv[2]}")


if __name__ == "__main__":
    main()
