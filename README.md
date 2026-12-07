# Character-Level GPT Language Model

## Overview

This project implements a decoder-only, character-level GPT-style
language model in PyTorch. It learns patterns in a text corpus and
generates new text one character at a time.

The script reads a text file named `input.txt`, builds a character
vocabulary, trains a Transformer language model to predict the next
character, and generates a sample of text after training.

## Model configuration

The current implementation uses:

  Setting                                     Value
  ------------------------------- -----------------
  Tokenization                      Character-level
  Context length (`block_size`)                 256
  Batch size                                     64
  Embedding dimension                           384
  Attention heads                                 6
  Transformer blocks                              6
  Dropout                                       0.2
  Learning rate                              0.0003
  Training iterations                         5,000
  Evaluation interval                500 iterations
  Evaluation batches per split                  200
  Optimizer                                   AdamW

The random seed is set to `1337`.

## Requirements

-   Python 3
-   PyTorch

Install PyTorch:

``` bash
pip install torch
```

## Dataset preparation

The script expects a UTF-8 text file named `input.txt` in the same
directory as `gpt.py`.

For the intended Tiny Shakespeare example corpus, download the text file
from:

``` text
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Place the downloaded file alongside `gpt.py`:

``` text
project/
├── gpt.py
└── input.txt
```

The script does not download the dataset automatically. It will raise a
file-not-found error if `input.txt` is missing.

## Run

From the project directory, execute:

``` bash
python gpt.py
```

The script automatically uses CUDA if available and otherwise uses the
CPU.

## How it works

1.  **Character vocabulary:** Collects the unique characters in the
    input text and creates character-to-integer (`stoi`) and
    integer-to-character (`itos`) mappings.
2.  **Train/validation split:** Uses the first 90% of the encoded text
    for training and the remaining 10% for validation.
3.  **Batch generation:** Samples sequences of up to 256 characters. The
    target sequence is shifted by one character so the model learns
    next-character prediction.
4.  **Causal self-attention:** Each position can attend only to itself
    and earlier positions, preventing access to future characters.
5.  **Transformer blocks:** Each block applies multi-head self-attention
    and a feed-forward network, with layer normalization and residual
    connections.
6.  **Optimization:** Trains with cross-entropy loss and the AdamW
    optimizer.
7.  **Text generation:** Samples the next character from the model's
    predicted probability distribution and appends it to the generated
    sequence.

## Main components

-   `Head`: Implements one masked self-attention head.
-   `MultiHeadAttention`: Runs multiple attention heads in parallel,
    concatenates their outputs, and projects them back to the embedding
    dimension.
-   `FeedFoward`: Implements the feed-forward network used inside each
    Transformer block.
-   `Block`: Combines attention and feed-forward sublayers with residual
    connections.
-   `GPTLanguageModel`: Adds token and position embeddings, stacks
    Transformer blocks, computes next-character logits, and provides the
    `generate` method.

## Output

While training, the script reports training and validation losses at the
configured evaluation intervals. After training, it prints 500 newly
generated characters.

## Notes

-   This is a small educational GPT-style implementation, not a
    pretrained GPT model.
-   The model's vocabulary is built from the contents of `input.txt`;
    use the same corpus format when preparing the input.
-   The generated text depends on the dataset, training run, and
    sampling process.
