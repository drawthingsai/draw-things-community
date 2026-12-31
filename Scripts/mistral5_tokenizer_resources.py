#!/usr/bin/env python3
"""Write Mistral 5's TiktokenTokenizer resources from tekken.json.

Usage: mistral5_tokenizer_resources.py TEKKEN_JSON OUTPUT_DIR
"""

import base64
import json
import sys
from pathlib import Path

tekken = json.loads(Path(sys.argv[1]).read_text())
output = Path(sys.argv[2])
config = tekken["config"]
offset = config["default_num_special_tokens"]
assert config["version"] == "v15" and offset == 1000 and config["default_vocab_size"] == 262144

# Keep all reserved IDs below the byte vocabulary. The generator lists only named markers.
alphabet = {b: chr(b) for b in [*range(33, 127), *range(161, 173), *range(174, 256)]}
missing = [b for b in range(256) if b not in alphabet]
alphabet.update({b: chr(256 + i) for i, b in enumerate(missing)})

vocabulary = {}
for rank, token in enumerate(tekken["vocab"][:config["default_vocab_size"] - offset]):
    data = base64.b64decode(token["token_bytes"], validate=True)
    assert token["rank"] == rank and (rank >= 256 or data == bytes([rank]))
    vocabulary["".join(alphabet[b] for b in data)] = offset + rank
assert len(vocabulary) == config["default_vocab_size"] - offset

# Tekken ranks concatenated bytes. List all valid splits in result-rank order,
# breaking ties by the ranks of the two operands, as in merges_mistral3.txt.
merges = []
for token in vocabulary:
    pairs = [(token[:i], token[i:]) for i in range(1, len(token))
             if token[:i] in vocabulary and token[i:] in vocabulary]
    assert len(token) == 1 or pairs
    pairs.sort(key=lambda pair: (vocabulary[pair[0]], vocabulary[pair[1]]))
    merges.extend(f"{a} {b}" for a, b in pairs)

(output / "vocab_mistral5.json").write_text(
    json.dumps(vocabulary, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
(output / "merges_mistral5.txt").write_text(
    "#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8")
print(f"{len(vocabulary)} tokens, {len(merges)} merges, {offset} reserved IDs")
