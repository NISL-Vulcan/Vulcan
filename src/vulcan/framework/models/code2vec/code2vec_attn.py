import torch.nn as nn
from vulcan.framework.utils.vocabulary import Vocabulary_c2s, PAD
from .path_encoder import PathEncoder
from .path_classifier import PathClassifier

class Code2VecAttn(nn.Module):
    def __init__(self, config, vocabulary: Vocabulary_c2s):
        super(Code2VecAttn, self).__init__()
        
        # Encoder
        self.encoder = PathEncoder(
            config.encoder,
            config.classifier.classifier_input_size,
            len(vocabulary.token_to_id),
            vocabulary.token_to_id[PAD],
            len(vocabulary.node_to_id),
            vocabulary.node_to_id[PAD],
        )
        
        # Classifier
        self.num_classes = 2
        self.classifier = PathClassifier(config.classifier, self.num_classes)

    def forward(self, samples, paths_for_label):
        return self.classifier(self.encoder(samples), paths_for_label)
