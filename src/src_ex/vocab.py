"""
vocabulary.py
=============
Loads the model vocabulary and enables fast token-ID lookup.

The vocabulary JSON produced by ``llm.get_path_to_vocabulary_json()``
maps integer token IDs (stored as string keys) to token strings::

    {"90": "{", "314": " {", "1083": "un", ...}

This class builds three indexes from that file:

    id_to_token   : dict[int, str]         raw lookup by ID
    token_to_id   : dict[str, int]         reverse lookup by exact string
    prefix_index  : dict[str, list[int]]   first meaningful char -> token IDs

The ``prefix_index`` is the hot path during constrained decoding:
at every generation step the decoder asks "which token IDs start with
char X?" and this answers in O(1).

CRITICAL INVARIANT -- leading spaces
------------------------------------
Token " {" (space + brace, id 314) and "{" (id 90) are DIFFERENT entries.
Both are valid when the JSON schema expects "{". The index strips leading
spaces before keying, so both land under the key "'{'". Missing this
causes the decoder to silently discard the leading-space variant, which
the model may actually prefer -- leading to a stuck generation loop.
"""

import json
from collections import defaultdict


class Vocabulary:
    """Maps token IDs to token strings and supports prefix-based lookup.

    Args:
        vocab_path: Absolute path to the vocabulary JSON file returned by
                    ``llm.get_path_to_vocabulary_json()``.
    """

    def __init__(self, vocab_path: str) -> None:
        """Load the vocabulary and build all lookup indexes.

        Args:
            vocab_path: Path to the vocabulary JSON file.
        """
        self.id_to_token: dict[int, str] = {}
        self.token_to_id: dict[str, int] = {}
        self.prefix_index: dict[str, list[int]] = defaultdict(list)
        self._load(vocab_path)

    def _load(self, vocab_path: str) -> None:
        """Read the JSON file and build all three indexes.

        Args:
            vocab_path: Path to the vocabulary JSON file.
        """
        with open(vocab_path, "r", encoding="utf-8") as fh:
            raw: dict[str, str] = json.load(fh)

        for token_str, str_id in raw.items():
            token_id = int(str_id)
            self.id_to_token[token_id] = token_str
            self.token_to_id[token_str] = token_id

            # Strip a possible leading space before indexing by first char,
            # so " {" and "{" both appear under key "{".
            stripped = token_str.lstrip("Ġ")
            if stripped:
                self.prefix_index[stripped[0]].append(token_id)

    def get_ids_starting_with(self, char: str) -> list[int]:
        """Return all token IDs whose string starts with *char*.

        Leading spaces are ignored: both " {" (id 314) and "{" (id 90)
        are returned when *char* is "{".

        Args:
            char: A single character.

        Returns:
            List of matching token IDs (may be empty).
        """
        return list(self.prefix_index.get(char, []))

    def get_ids_for_exact_string(self, target: str) -> list[int]:
        """Return token IDs whose stripped string equals *target* exactly.

        Used to precompute function-name token IDs and JSON key IDs.

        Args:
            target: The exact string to match (without leading space).

        Returns:
            List of matching token IDs (usually one element).
        """
        result: list[int] = []
        for token_id, token_str in self.id_to_token.items():
            if token_str.lstrip(" ") == target:
                result.append(token_id)
        return result

    def get_ids_with_prefix(self, prefix: str) -> list[int]:
        """Return token IDs whose stripped string starts with *prefix*.

        Used during multi-token function-name generation: once the name
        starts with "fn_add", only tokens continuing that prefix are valid.

        Args:
            prefix: The string prefix to match.

        Returns:
            List of matching token IDs.
        """
        result: list[int] = []
        for token_id, token_str in self.id_to_token.items():
            stripped = token_str.lstrip(" ")
            if stripped.startswith(prefix) or prefix.startswith(stripped):
                result.append(token_id)
        return result

    def decode_ids(self, token_ids: list[int]) -> str:
        """Convert a list of token IDs back to a plain string.

        Args:
            token_ids: List of integer token IDs.

        Returns:
            Concatenated token strings.
        """
        return "".join(self.id_to_token.get(tid, "") for tid in token_ids)

    def __len__(self) -> int:
        """Return the total number of entries in the vocabulary."""
        return len(self.id_to_token)