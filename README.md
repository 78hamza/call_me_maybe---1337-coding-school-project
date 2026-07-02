*This project has been created as part of the 42 curriculum by hbouzian.*

---

# Description

`call_me_maybe` project is part of the 42 Common Core projects, that introducing the concept of LLMs
and how we can controlling them, by applying the constrained decoding techniques on the llm output generation. The final result of this call_me_maybe program project is a json file, that contains a list of objects, each object with three keys: {prompt, name, parameters}.

# Instructions

In this project we have a Makefile file that automates all the utilisations of this `call_me_maybe` program, follow these instructions for best experience using this `call_me_maybe` project.

### install and building:

#### with make tool:
```shell
make install
```
#### with uv:
```shell
uv sync
```

### Runs the prograsm:
### with make tool:
```shell
make run
```
#### with uv:
```shell
uv run python -m src -functions_definition <functions_definition file> -input <functions_calling_example file> -output <function_calling_results file>
```

### Cleans the project useless files/folders:
```shell
make clean
```

### Run the lint checker with mypy and flake8:
```shell
make lint
```

### Strict lint checker:
```shell
make lint-strict
```

### Runs the test (pytest tests):
```shell
make test
```

# Resources

### LLMs:

#### Hugging Face:
<a src="https://huggingface.co/learn/agents-course/en/unit1/what-are-llms">What are LLMs?</a>

### The BPE tokenizer learning:

#### Hugging Face artical:
<a src="https://huggingface.co/learn/llm-course/en/chapter6/5">Byte-Pair Encoding tokenization</a>

#### Youtube video:
<a src="https://youtu.be/zduSFxRajkE">
Let's build the GPT Tokenizer</a>

### Transformers, attention/self-attention:

#### Hugging Face artical:
<a src="https://huggingface.co/learn/llm-course/en/chapter1/4">
How do Transformers work?</a>

#### Attention and self attentino:
<a src="https://www.geeksforgeeks.org/nlp/attention-vs-self-attention-in-transformers/">Attention vs. Self-Attention in Transformers</a>

### UTF-X encoding:

<a src="https://datatracker.ietf.org/doc/html/rfc3629?__cf_chl_f_tk=VuhFo3TisksGSEJqqG0nPsOTS5n8LtE23hp.XPK73.M-1783020416-1.0.1.1-FkbUpRvJ3PD..omODHD.MNl7BqGFkt5XZjb4_U7J.Ho">UTF-8, a transformation format of ISO 10646</a>

### WebGPT, web scrapping LLM research - Function Calling:

<a src="https://cdn.openai.com/WebGPT.pdf">WebGPT: Browser-assisted question-answering with
human feedback</a>

### Function Calling:

<a src="https://youtu.be/KUEmEb71vzQ">
Function Calling is All You Need — Full Workshop, with Ilan Bigio of OpenAI</a>

### AI use case:

`Claude AI` was very helpfull in term of learning and debugging with me, for my workspace with this model, I set some of skills to help me learn more then understanding the problems.

# Algorithm explanation

# Design decision

# Performance analysis

# Challenges faced

# Testing strategy

# Example Usage
