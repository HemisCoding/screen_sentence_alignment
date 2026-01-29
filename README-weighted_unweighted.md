1. Overview
This project implements a reference based sentence alignment method for multilingual texts.

All sentences from different languages are aligned to a single reference language, which is English by default.
The alignment is solved as a global assignment problem using the Hungarian algorithm.

Sentence embeddings and cosine similarity are used to measure semantic similarity between sentences.
The method is model agnostic, meaning that any sentence encoder that produces fixed size embeddings can be used, such as LaBSE or MiniLM.

The implementation supports both unweighted and weighted alignment, where additional structural information can be included in the cost function.



2. Main Idea
English is used as a fixed reference language.
For each stimulus, sentences from other languages are aligned to English sentences using a global optimization step.

Because sentences can appear on different screens and are not structurally aligned, greedy alignment is not suitable.
Instead, the Hungarian algorithm is used to find the globally optimal sentence matching.

A weighted version of the alignment can be enabled, which adds penalties for low semantic similarity and large screen distance.



3. Design Principles
The alignment is reference based, meaning all languages are aligned towards English.

The alignment logic is independent of the embedding model.
Only the encoder is responsible for generating embeddings.

Encoders are pluggable and can be replaced without changing the alignment code.

The encoder automatically selects CPU or CUDA, depending on availability.



4. Architecture
The implementation is split into three main parts.

### Sentence Splitting
A sentence splitting function is provided by the user.
It receives raw text and returns a list of sentences.
```python
def split_sentences(text):
    ...
```

### Sentence Encoder
A generic encoder interface is defined.
```python
class SentenceEncoder:
    def encode(self, sentences):
        raise NotImplementedError
```

A concrete implementation is provided for HuggingFace transformer models.
```python
class TransformerSentenceEncoder(SentenceEncoder):
    ...
```
This encoder works with multilingual models such as
sentence-transformers/LaBSE
paraphrase-multilingual-MiniLM-L12-v2
and other similar sentence transformers.


### Hungarian Reference Aligner
```python
class HungarianReferenceAligner:
    ...
```
This component performs the actual alignment.
It uses English as the reference language.
It computes cosine similarity between sentence embeddings.
It builds a cost matrix and applies the Hungarian algorithm.
It supports both unweighted and weighted cost functions.
It processes data directly from a DataFrame.


5. Example Usage:
- Create an encoder:
<!-- encoder = TransformerSentenceEncoder(
    model_name="sentence-transformers/LaBSE",
    device=None,
    batch_size=32
) -->

- Create the aligner:
<!-- aligner = HungarianReferenceAligner(
    encoder=encoder,
    reference_language="en",
    weighted=True,
    sim_thresh=0.65,
    alpha_sem=1.0,
    alpha_screen=0.15
) -->

- Run alignment on a DataFrame:
<!-- alignment_df = aligner.run(
    sentences_df=sentences_df,
    model_name="LaBSE"
)

alignment_df.head() -->

To run the unweighted version, set weighted=False when creating the aligner.