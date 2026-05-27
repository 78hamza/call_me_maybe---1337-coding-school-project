from llm_sdk import Small_LLM_Model
import json
import time


def main():
    # testing the encode and the decoding

    llm = Small_LLM_Model()
    text = """
    hello world 1337
    """
    
    print("Testing the encodes and decodes")
    encoding = llm.encode(text)
    decoding = llm.decode(encoding)

    print(encoding)
    print(decoding)
    print()
    
    print("---- testing the get logits of an input token ids")
    ids = [n for n in encoding[0]]
    logits = llm.get_logits_from_input_ids(ids)
    # print(f"logits: \n{logits}")
    
    print("\n----  get path to vocab file ---------")
    vocab_file = llm.get_path_to_vocab_file()
    with open(vocab_file, 'r') as f:
        vocab_data = f.read()
    with open("vocab.json", 'w') as f:
        f.write(vocab_data)

    # calcualte the vocab size
    print("\n------calculates the vocab size: ")
    with open(vocab_file, 'r') as f:
        vocab = json.load(f)

    vocab_size = len(vocab)
    print("vocab size: ", end=" ")
    print(vocab_size)

    print("\n-------- get the path, data to the tokenizer file ------------")
    tokenizer_file = llm.get_path_to_tokenizer_file()
    tokenizer_file_data = None

    with open(tokenizer_file, 'r') as f:
        tokenizer_file_data = f.read()

    with open("tokenizer_file.json", "w") as f:
        f.write(tokenizer_file_data)


if __name__ == "__main__":
    main()
