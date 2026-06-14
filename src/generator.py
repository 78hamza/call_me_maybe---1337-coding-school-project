"""
generator.py

Runs the LLM and the constrained decoder to produce one FunctionCall
per natural-language pompt.

Two algorithms:
Phase A: Function selection (1 forward pass)
    Build a prompt listing all available function. Constrains the logits
    to only function-name tokens. argmax -> the chosen FunctionDefinition.

Phase B: Argument extraction (N forward pass)
    Build a prompt describing the function schema.
    Run the autoregressive loop until the state machine
    reaches DONE, the accumulated state.generated_text
    is valid JSON by construction

SDK contract:
- encode(text) returns a torch.Tensor of shape (1,N). we convert
it to list[int] with [0].tolist() immediatly.
- get_logits_from_input_ids(list[int]) returns a plain list[float]
already sliced to the last position (the next-token distribution)
"""