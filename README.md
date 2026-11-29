# formal-vs-statistical-tokenization
This repository is a Schreyer Honors Option project comparing two ways of tokenizing source code: formal, rule-based lexers like those inside real compilers, and learned tokenizers that infer the rules from data. Five tokenizers are implemented for C23, defined https://cigix.me/c23. Each tokenizer is run on a held-out test corpus of C code and scored against clang's lexer as the reference, using token accuracy, boundary F1, runtime, and memory.

- **Formal (rule-based) tokenizer** I implement the formal tokenization using ordered regex. A set of regular expressions are matched to the input with the longest match choosen. Ties go to keywords.
- **Simple classifier**
- **Statistical (learned) tokenizer** I implement a model like the ones in NLP pipelines. A model learns the rules from labelled examples generated using the clang compiler.

## Setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check that clang and the GPU are visible:
```
clang --version
python3 -c "import torch; print(torch.cuda.is_available())"
```

## Usage

Used to remove preprocessor directives to prevent clang from lexing linked code.
```
for file in corpus/evaluation/data/*.c; do
    python3 preprocessor.py "$file" "corpus/evaluation/preprocessed_data/$(basename "$file" .c)_preprocessed.c"
done
```
```
for file in corpus/training/data/*.c; do
    python3 preprocessor.py "$file" "corpus/training/preprocessed_data/$(basename "$file" .c)_preprocessed.c"
done
```

Used to generate clang tokenization of cleaned c-code.
```
for file in corpus/evaluation/preprocessed_data/*.c; do
    python3 clang_tokenization.py "$file" "corpus/evaluation/clang_tokenization/$(basename "$file" .c)_clang_tokenization.txt"
done
```
```
for file in corpus/training/preprocessed_data/*.c; do
    python3 clang_tokenization.py "$file" "corpus/training/clang_tokenization/$(basename "$file" .c)_clang_tokenization.txt"
done
```

Used to train the model.
```
python3 statistical/train.py --data corpus/training/preprocessed_data --epochs 3
```

Used to evaluate the model.
```
python3 statistical/evaluate.py --ckpt ckpt --data corpus/evaluation/preprocessed_data
```

Used to evaluate tokenization against clang tokenization.
```
python3 evaluation.py formal/formal_tokenization.py formal corpus/evaluation/preprocessed_data corpus/evaluation/clang_tokenization
```
```
python3 evaluation.py statistical/statistical_tokenization.py statistical corpus/evaluation/preprocessed_data corpus/evaluation/clang_tokenization
```