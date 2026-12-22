import sentencepiece as spm

text = "I am playing played player players"
max_length = 15

for algo in ["bpe", "unigram"]:
    print("="*50)
    print(f"Algorithm: {algo.upper()}")
    print("="*50)

    spm.SentencePieceTrainer.train(
        input = "words.txt",
        model_prefix = f"spm_{algo}",
        vocab_size = 30,
        model_type = algo,
        hard_vocab_limit = False,
        pad_id = 1,
        unk_id = 0,
        pad_piece = "[PAD]",
        unk_piece = "[UNK]",
        bos_id=-1,
        eos_id=-1,
        minloglevel = 2
    )

    sp = spm.SentencePieceProcessor()
    sp.load(f"spm_{algo}.model")

    tokens = sp.encode(text, out_type=str)
    token_ids = sp.encode(text, out_type=int)

    real_count = len(tokens)
    pad_count = max_length - real_count
    attention_mask = [1] * real_count + [0] * pad_count
    tokens = tokens + ["[PAD]"] * pad_count
    token_ids = token_ids + [sp.pad_id()] * pad_count

    decoded_text = sp.decode(token_ids)
    text_count = len(tokens)

    print()
    print("Tokens:", tokens)
    print("Token IDs:", token_ids)
    print("Attention Mask:", attention_mask)
    print("Decoded Text:", decoded_text)
    print("Text Count:", text_count)
    print()