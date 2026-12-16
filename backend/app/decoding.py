def ctc_greedy_decode(frame_ids, vocab):
    # Collapse repeats and remove CTC blank (0). Vocabulary IDs start at 1.
    tokens, previous = [], None
    for idx in frame_ids:
        idx = int(idx)
        if idx != previous and idx != 0:
            vocab_idx = idx - 1
            if 0 <= vocab_idx < len(vocab):
                tokens.append(vocab[vocab_idx])
        previous = idx
    return tokens
