import tokenizerV1 as t1
import tokenizerv2 as t2
from importlib.metadata import version
import tiktoken 
import GPTDatasetV1
from torch.utils.data import DataLoader

print("tiktoken version:", version("tiktoken"))


with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
#print("Total number of character:", len(raw_text))
#print(raw_text[:99])

import re
text = "Hello, world. This, is a test."
result = re.split(r'(\s)', text)
#print(result)

result = re.split(r'([,.]|\s)', text)
#print(result)

result = [item for item in result if item.strip()]
#print(result)

text = "Hello, world. Is this-- a test."
result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
result = [item.strip() for item in result if item.strip()]
#print(result)

preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
#print(preprocessed)

all_words = sorted(set(preprocessed))
vocab_size = len(all_words)
#print("Vocabulary size:", vocab_size)

vocab = {token:integer for integer, token in enumerate(all_words)}
for i, item in enumerate(vocab.items()):
    #print(item)
    if i >= 50:
        break

all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])

vocab = {token:integer for integer, token in enumerate(all_tokens)}

t1 = t1.tokenizerV1(vocab)

text = """" It's the last he painted, you know," Mrs. Gisburn said with pardonable pride."""
ids = t1.encode(text)
#print("Encoded IDs:", ids)

#print(tokenizer.decode(ids))

t2 = t2.tokenizerV2(vocab)

text = "Hello, do you like tea?"
#print(t2.encode(text))


text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."

text = " <|endoftext|> ".join((text1, text2))

#print(text)

#print(t2.encode(text))
#print(t2.decode(t2.encode(text)))

#for i, item in enumerate(list(vocab.items() ) [-5:]):
  #print(item)

tokenizer = tiktoken.get_encoding("gpt2")

text = ("Hello, do you like tea? <|endoftext|> In the sunlit terraces" "of someunknownPlace.")

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
#print(integers)

#print(tokenizer.encode("Akwirw ier", allowed_special={"<|endoftext|>"}))

strings = tokenizer.decode(integers)
#print(strings)

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

enc_text = tokenizer.encode(raw_text, allowed_special={"<|endoftext|>"})
print(len(enc_text))

enc_sample = enc_text[50:]

context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]
print(f"x: {x}")
print(f"y:      {y}")

#for i in range(1, context_size+1):
#    context = enc_sample[:i]
#    desired = enc_sample[i]
#    print(context, "---->", desired)

#for i in range(1, context_size+1):
#    context = enc_sample[:i]
#    desired = enc_sample[i]
#    print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))

def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):

    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader


with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

dataloader = create_dataloader_v1(raw_text, batch_size=1, max_length=4, stride=1, shuffle=False)
data_iter = iter(dataloader)
first_batch = next(data_iter)
print(first_batch)