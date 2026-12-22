from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
trainer = BpeTrainer(vocab_size=30,special_tokens=["[UNK]","[PAD]"])
tokenizer.pre_tokenizer = Whitespace()
tokenizer.train(["./words.txt"], trainer)

tokenizer.enable_padding(length=15, pad_token="[PAD]")

text="I am playing played player players"
response = tokenizer.encode(text) 
tokens= response.tokens
token_ids= response.ids
decoded_text=tokenizer.decode(token_ids,skip_special_tokens=False)
token_coutn= len(tokens)
attention_mask= response.attention_mask

print()
print("Tokens:", tokens)
print("Token IDs:", token_ids)
print("Decoded Text:", decoded_text)
print("Token Count:", token_coutn)
print("Attention Mask:", attention_mask)