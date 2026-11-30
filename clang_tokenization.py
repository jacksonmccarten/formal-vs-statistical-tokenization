'''
Saves the clang tokenization of file.c into output.c in the form
<token> <lexeme> <starting line> <starting column>

usage: python3 clang_tokenization.py input.c output.c
'''
import sys
import subprocess
import re
from pathlib import Path

# regular expression to match raw clang output
# (older clang separates the fields with tabs, newer clang with spaces, so accept either)
pattern = r"^(\w+)\s+'(.*)'\s[\s\S]*?Loc=<(.+?):(\d+):(\d+)"

# newer clang escapes the lexeme like a C string: \\ \" \t \n and \ooo (octal) for other bytes.
# This undoes that so the lexeme is exactly the text in the source file.
escape_pattern = re.compile(rb'\\(\\|"|t|n|[0-7]{3})')
escapes = {b"\\": b"\\", b'"': b'"', b"t": b"\t", b"n": b"\n"}

def unescape(lexeme):
    raw = escape_pattern.sub(
        lambda m: escapes.get(m.group(1)) or bytes([int(m.group(1), 8)]),
        lexeme.encode("utf-8"))
    return raw.decode("utf-8", errors="replace")

def get_clang_tokenization(path):
    clang_raw = subprocess.run(
        # c2x is the C23 standard (clang < 18 only accepts the c2x spelling)
        ["clang", "-std=c2x", "-fsyntax-only", "-Xclang", "-dump-tokens", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )

    # create the output folder if it doesn't exist yet
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    with open(sys.argv[2], "w") as output:
        for line in clang_raw.stderr.splitlines():
            match = re.search(pattern, line)
            if match:
                token = match.groups()[0]
                lexeme = unescape(match.groups()[1])
                starting_line = match.groups()[-2]
                starting_column = match.groups()[-1]
                if(token != "eof"):
                    output.write(f"{token}\t{lexeme}\t{starting_line}\t{starting_column}\n")
                else:
                    #removes empty line
                    output.seek(output.tell() - 1)
                    output.truncate()
                    return True
            else:
                return False

def main():
    if len(sys.argv) != 3:
        print("error must be called in form:\npython3 clang_tokenization.py input.c output.c")
    else:
        if(get_clang_tokenization(sys.argv[1])):
            print(f"Clang tokenization saved to {sys.argv[2]}")
        else:
            print("Error formatting clang tokenizing.")

if __name__ == "__main__":
    main()