# GloVe vectors for the IVDetect dataset builder

`IVDetectDataset_build.py` reads AST and PDG word vectors from a `glove/`
directory next to it. The vectors are produced with Stanford's GloVe
implementation (https://github.com/stanfordnlp/GloVe), which is not vendored
here:

1. Clone GloVe into `glove/` and build it (`make`).
2. Run the dataset builder's word-export step to write `glove/ast_word.txt`
   and `glove/pdg_word.txt`.
3. Train the vectors with GloVe's `demo.sh` pipeline, producing
   `glove/ast_vectors.txt` and `glove/pdg_vectors.txt`.
