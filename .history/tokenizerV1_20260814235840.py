
import re


class tokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab    # Stores the vocab as a class attribute for access in the encode and decode methods
        self.int_to_str = {i:s for s,i in vocab.items()}    # Creates an inverse vocab that maps token IDs back to the original text tokens

    def encode(self, text):     # Processes input text into token IDs
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        return [self.str_to_int[s] for s in preprocessed]

    def decode(self, encoded):      # Converts token IDs back into text
        text = " ".join([self.int_to_str[i] for i in encoded])
        return re.sub(r'\s+([,.?!"()\'])', r'\1', text)     # Removes spaces before the specified punctuation