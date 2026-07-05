*This project has been created as part of the 42 curriculum by hbouzian.*

---

# Description

`call_me_maybe` is part of the 42 Common Core projects. It introduces the concept of LLMs and how we can control them by applying constrained decoding techniques to the LLM output generation. The final result of this program is a JSON file that contains a list of objects, each object with three keys: {prompt, name, parameters}.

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

# Design decision

# Performance analysis

# Challenges faced

# Testing strategy

# Example Usage
