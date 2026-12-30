import torch
import numpy as np
import numpy
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from vulcan.framework.utils.training import cut_sys_encoded_contexts


class MulVDP_BLSTM(nn.Module):
    _negative_value = -np.inf
    _activations = {
        "relu": nn.ReLU(),
        "sigmoid": nn.Sigmoid(),
        "tanh": nn.Tanh(),
        "lkrelu": nn.LeakyReLU(0.3)
    }

    def __init__(self, config, vocabulary):
        super(MulVDP_BLSTM, self).__init__()
        self._config = config
        self._vocabulary = vocabulary

        self.init_layers()

    def _get_activation(self, activation_name: str) -> torch.nn.Module:
        if activation_name in self._activations:
            return self._activations[activation_name]
        raise KeyError(f"Activation {activation_name} is not supported")

    def init_layers(self):
        # LSTM layers
        self.g_blstm = nn.LSTM(
            input_size=self._config.global_encoder.embedding_size,
            hidden_size=self._config.global_encoder.rnn_size,
            num_layers=self._config.global_encoder.rnn_num_layers,
            bidirectional=self._config.global_encoder.use_bi_rnn,
            dropout=self._config.global_encoder.rnn_dropout
            if self._config.global_encoder.rnn_num_layers > 1 else 0,
            batch_first=True)
        self.l_blstm = nn.LSTM(
            input_size=self._config.local_encoder.embedding_size,
            hidden_size=self._config.local_encoder.rnn_size,
            num_layers=self._config.local_encoder.rnn_num_layers,
            bidirectional=self._config.local_encoder.use_bi_rnn,
            dropout=self._config.local_encoder.rnn_dropout
            if self._config.local_encoder.rnn_num_layers > 1 else 0,
            batch_first=True)

        # Dropout layers
        self.g_dropout_rnn = nn.Dropout(self._config.global_encoder.rnn_dropout)
        self.l_dropout_rnn = nn.Dropout(self._config.global_encoder.rnn_dropout)

        # Hidden layers
        layers = [
            nn.Linear(self._config.classifier.hidden_size, self._config.classifier.hidden_size),
            self._get_activation(self._config.classifier.activation),
            nn.Dropout(0.5)
        ]
        for _ in range(self._config.classifier.n_hidden_layers - 1):
            layers += [
                nn.Linear(self._config.classifier.hidden_size, self._config.classifier.hidden_size),
                self._get_activation(self._config.classifier.activation),
                nn.Dropout(0.5)
            ]
        self.hidden_layers = nn.Sequential(*layers)

        # Output layer
        self.out_layer = nn.Linear(self._config.classifier.hidden_size, 2)

    def txt_rnn_embedding(self, txt: torch.Tensor, words_per_label: List[int], op: str):
        x, masks = cut_sys_encoded_contexts(
            txt, words_per_label, self._config.hyper_parameters.seq_len,
            self._negative_value)
        
        lengths_per_label = [
            min(self._config.hyper_parameters.seq_len, word_per_label.item())
            for word_per_label in words_per_label
        ]
        # accelerating packing
        with torch.no_grad():
            first_pad_pos = torch.from_numpy(numpy.array(lengths_per_label))
            sorted_path_lengths, sort_indices = torch.sort(first_pad_pos,
                                                           descending=True)
            _, reverse_sort_indices = torch.sort(sort_indices)
            sorted_path_lengths = sorted_path_lengths.to(torch.device("cpu"))
        x = x[sort_indices]
        x = nn.utils.rnn.pack_padded_sequence(x,
                                              sorted_path_lengths,
                                              batch_first=True)

        # (batch size, seq len, 2 * hidden size), h_n: (num layers * 2, batch size, hidden size)
        if op == "global":
            _, (h_n, _) = self.g_blstm(x)
        else:
            _, (h_n, _) = self.l_blstm(x)
        # (batch size, num layers * 2, hidden size)
        h_n = h_n.permute(1, 0, 2)
        h_n = torch.sum(h_n, dim=1)  # (batch size, hidden size)
        if op == "global":
            h_n = self.g_dropout_rnn(h_n)[reverse_sort_indices]
        else:
            h_n = self.l_dropout_rnn(h_n)[reverse_sort_indices]

        return h_n

    def forward(self, gadgets: torch.Tensor, global_words_per_label: List[int], attns: torch.Tensor, local_words_per_label: List[int]) -> torch.Tensor:
        """
        :param gadgets: (total word length, input size)
        :param global_words_per_label: word length for each label (global)
        :param attns: (total word length, input size) local attention input
        :param local_words_per_label: word length for each label (local)
        :return: (batch size, output size)
        """

        batch_size = len(global_words_per_label)
        g_x = self.txt_rnn_embedding(gadgets, global_words_per_label, "global")
        l_x = self.txt_rnn_embedding(attns, local_words_per_label, "local")
        # (batch size, hidden size)
        concat = torch.cat([g_x, l_x], dim=-1)

        out = self.out_layer(
            self.hidden_layers(concat))  # (batch size, output size)
        # out_prob = F.softmax(out.view(batch_size, -1)) # (batch size, output size)
        out_prob = torch.log_softmax(out.view(batch_size, -1),
                                     dim=1)  # (batch size, output size)

        return out_prob
