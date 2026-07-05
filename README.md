*This project has been created as part of the 42 curriculum by hbouzian.*

---

# Description

`call_me_maybe` is part of the 42 Common Core projects. It introduces the concept of LLMs and how we can control them by applying constrained decoding techniques to the LLM output generation. The final result of this program is a JSON file that contains a list of objects, each object with three keys: {prompt, name, parameters}. The constrained decoding guarantees 100% syntactically valid JSON output regardless of the model's raw predictions.

# Instructions

This project has a Makefile that automates all usage of the `call_me_maybe` program. Follow these instructions for the best experience.

### Install and build:

#### with make:
```shell
make install
```

#### with uv:
```shell
uv sync
```

### Run the program:

#### with make:
```shell
make run
```

#### with uv:
```shell
uv run python -m src --functions_definition <functions_definition file> --input <function_calling_tests file> --output <function_calling_results file>
```

All flags are optional. If omitted, the defaults are used:
- functions definition: `src/data/input/functions_definition.json`
- input: `src/data/input/function_calling_tests.json`
- output: `src/data/output/function_calling_results.json`

### Clean generated files/folders:
```shell
make clean
```

### Run the lint checkers (mypy and flake8):
```shell
make lint
```

### Strict lint checker:
```shell
make lint-strict
```

### Run the tests (pytest):
```shell
make test
```

# Resources

### LLMs:

[What are LLMs? — Hugging Face](https://huggingface.co/learn/agents-course/en/unit1/what-are-llms)

### BPE tokenizer:

[Byte-Pair Encoding tokenization — Hugging Face](https://huggingface.co/learn/llm-course/en/chapter6/5)

[Let's build the GPT Tokenizer — YouTube](https://youtu.be/zduSFxRajkE)

### Transformers, attention/self-attention:

[How do Transformers work? — Hugging Face](https://huggingface.co/learn/llm-course/en/chapter1/4)

[Attention vs. Self-Attention in Transformers — GeeksforGeeks](https://www.geeksforgeeks.org/nlp/attention-vs-self-attention-in-transformers/)

### UTF-8 encoding:

[UTF-8, a transformation format of ISO 10646 — RFC 3629](https://datatracker.ietf.org/doc/html/rfc3629)

### WebGPT, web scraping LLM research — Function Calling:

[WebGPT: Browser-assisted question-answering with human feedback](https://cdn.openai.com/WebGPT.pdf)

### Function Calling:

[Function Calling is All You Need — Full Workshop, with Ilan Bigio of OpenAI](https://youtu.be/KUEmEb71vzQ)

### AI use:

`Claude AI` was very helpful for learning and debugging. For my workspace with this model, I set up custom skills to help me learn concepts deeply rather than just receiving solutions. All code was written by me; AI was used for concept explanations, debugging guidance, and reviewing my implementations.

# Algorithm explanation

My program splits the work into two phases:

#### Phase A: function selection (`select_function`)

In this phase we focus on selecting the right function. We build a prompt listing all the available functions with their descriptions, and we generate the function name token by token from the LLM forward passes, with the logits masked to only tokens that continue a valid function name.

The reason we generate token by token: all the function names share the `fn` prefix, so a single forward pass gives a token like `fn` that matches every function and cannot discriminate between them. Instead, after each generated token we filter the candidate list to the functions whose names start with the accumulated string, and we stop as soon as exactly one candidate remains — that function is the selection. This keeps the choice in the hands of the LLM's logits (not heuristics), while the mask guarantees it can only spell names that actually exist.

#### Phase B: argument extraction (`generate_json`)

After the function is selected, we build an extraction prompt that lists the function, its parameters and their types. Then we run the constrained decoding loop: at each step, one forward pass produces the logits for the next token, the state machine (`GenerationState`) reports which tokens are legal at the current position in the JSON grammar, the decoder masks all other logits to -inf, and argmax picks the best legal token. The chosen token advances the state, and the loop continues until we reach the `DONE` state, where we stop.

Because every single token was legal at its position, the accumulated output is valid JSON by construction — no repair step is needed. The JSON string is then parsed, the parameter values are coerced to their declared types (numbers to float, booleans to bool), and the final result is assembled as {prompt, name, parameters}, where the prompt is copied from the input, not generated.

# Design decisions

One thing I was thinking about: why not just use regex to validate the tokens the LLM produces, checking the output token by token? The problem is the difference in language classes. Regex matches regular languages, but our result must be 100% valid JSON, and JSON is a context-free language — which regular expressions provably cannot validate, since nested braces require counting that finite automata cannot do. So we have to look for something else, like a state machine design. A state machine is based on tracking states, where each state depends on a specific token or tokens, so we keep advancing states until we reach the `DONE` state in our program, where we stop and consider the generation complete. The only regex in the project lives in the fallback parser, which runs only after generation if `json.loads` fails — never inside the decoding loop.

Another important decision came from reading the actual `llm_sdk` source instead of relying on the subject's description. The subject describes `get_logits_from_input_ids` as taking and returning tensors, but the real SDK takes a plain `list[int]` and returns a plain `list[float]`, already sliced to the last position. Adapting to the real source meant my code never needs to import torch at all — the SDK does all the tensor work internally.

Finally, for function selection, a single forward pass with argmax cannot choose between functions, because all names share the `fn` prefix and the highest-scoring token matches every candidate. This is why the selection is a constrained generation loop with candidate filtering, rather than a one-shot classification.

# Performance analysis

All 11 test prompts produce output, with 11/11 fully correct parameter values. The output is 100% valid JSON by construction. A full run takes approximately <FILL: N minutes> on CPU, and the program never crashes: any failure on an individual prompt is caught, logged, and the pipeline continues with the remaining prompts.

The weakest case is `fn_substitute_string_with_regex`, which has three abstract string parameters — the hardest extraction task for a 0.6B model.

# Challenges faced

- **Multi-token names and keys:** function names like `fn_reverse_string` and parameter names like `source_string` span multiple tokens, so they cannot be matched in a single step. They must be built incrementally, tracking what has been spelled so far and constraining each step to valid continuations.
- **The real SDK contract:** the subject describes a tensor-based interface, but the actual `llm_sdk` source works with plain Python lists. Trusting the source over the spec simplified the code and removed the need for torch entirely.
- **Bundled multi-character tokens:** the vocabulary contains tokens like `"}` that carry several JSON characters at once, which breaks a one-phase-per-token state machine. This was solved by constraining structural positions to exact single-character tokens.
- **Model limitations on hard extractions:** the 0.6B model tends to ramble on functions with multiple abstract string parameters. A string-length cap in the decoder forces strings to close, guaranteeing the JSON still terminates and parses.

# Testing strategy

The project includes pytest unit tests for the pure, deterministic components: `_coerce` (type coercion for all declared types) and `Vocabulary` (exact-string and prefix lookups, tested against a small hand-built vocabulary using pytest fixtures). Integration testing was done manually by running the full pipeline against all test prompts and verifying the output structure and values. Given more time, I would add unit tests for the decoder's `mask_logits` and the state machine's phase transitions.

# Example Usage

```shell
uv run python -m src --functions_definition src/data/input/functions_definition.json --input src/data/input/function_calling_tests.json --output src/data/output/function_calling_results.json
```

Example output (`function_calling_results.json`):

```json
[
    {
        "prompt": "What is the sum of 2 and 3?",
        "name": "fn_add_numbers",
        "parameters": {
            "a": 2.0,
            "b": 3.0
        }
    },
    {
        "prompt": "Reverse the string 'hello'",
        "name": "fn_reverse_string",
        "parameters": {
            "s": "hello"
        }
    }
]
```