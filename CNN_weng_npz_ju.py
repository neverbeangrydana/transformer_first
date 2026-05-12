# -*- coding: utf-8 -*-
# n_iteration和checkpoint_iter，测试时设300，正式训练设100000

"""
Chatbot Tutorial
================
**Author:** `Matthew Inkawhich <https://github.com/MatthewInkawhich>`_
"""

######################################################################
# In this tutorial, we explore a fun and interesting use-case of recurrent
# sequence-to-sequence models. We will train a simple chatbot using movie
# scripts from the `Cornell Movie-Dialogs
# Corpus <https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html>`__.
#
# Conversational models are a hot topic in artificial intelligence
# research. Chatbots can be found in a variety of settings, including
# customer service applications and online helpdesks. These bots are often
# powered by retrieval-based models, which output predefined responses to
# questions of certain forms. In a highly restricted domain like a
# company’s IT helpdesk, these models may be sufficient, however, they are
# not robust enough for more general use-cases. Teaching a machine to
# carry out a meaningful conversation with a human in multiple domains is
# a research question that is far from solved. Recently, the deep learning
# boom has allowed for powerful generative models like Google’s `Neural
# Conversational Model <https://arxiv.org/abs/1506.05869>`__, which marks
# a large step towards multi-domain generative conversational models. In
# this tutorial, we will implement this kind of model in PyTorch.
#
# .. figure:: /_static/img/chatbot/bot.png
#    :align: center
#    :alt: bot
#
# .. code:: python
#
#   > hello?
#   Bot: hello .
#   > where am I?
#   Bot: you re in a hospital .
#   > who are you?
#   Bot: i m a lawyer .
#   > how are you doing?
#   Bot: i m fine .
#   > are you my friend?
#   Bot: no .
#   > you're under arrest
#   Bot: i m trying to help you !
#   > i'm just kidding
#   Bot: i m sorry .
#   > where are you from?
#   Bot: san francisco .
#   > it's time for me to leave
#   Bot: i know .
#   > goodbye
#   Bot: goodbye .
#
# **Tutorial Highlights**
#
# -  Handle loading and preprocessing of `Cornell Movie-Dialogs
#    Corpus <https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html>`__
#    dataset
# -  Implement a sequence-to-sequence model with `Luong attention
#    mechanism(s) <https://arxiv.org/abs/1508.04025>`__
# -  Jointly train encoder and decoder models using mini-batches
# -  Implement greedy-search decoding module
# -  Interact with trained chatbot
#
# **Acknowledgements**
#
# This tutorial borrows code from the following sources:
#
# 1) Yuan-Kuei Wu’s pytorch-chatbot implementation:
#    https://github.com/ywk991112/pytorch-chatbot
#
# 2) Sean Robertson’s practical-pytorch seq2seq-translation example:
#    https://github.com/spro/practical-pytorch/tree/master/seq2seq-translation
#
# 3) FloydHub’s Cornell Movie Corpus preprocessing code:
#    https://github.com/floydhub/textutil-preprocess-cornell-movie-corpus
#


######################################################################
# Preparations
# ------------
#
# To start, Download the data ZIP file
# `here <https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html>`__
# and put in a ``data/`` directory under the current directory.
#
# After that, let’s import some necessities.
#

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import sklearn.metrics
import torch
from torch.jit import script, trace
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
import csv
import random
import re
import os
import unicodedata
import codecs
from io import open
import itertools
import math
import pandas as pd
from torch.amp import autocast, GradScaler
#from DenseOpticalFlowCalcAndReorder_230620 import generateCsvBeforeTrainAndTest
from torch.utils.data import Dataset

#os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
#os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
#os.environ["CUDA_VISIBLE_DEVICES"] = '0,1'


import numpy as np
from pandas.core.frame import DataFrame
from random import sample
import torch.multiprocessing as mp
from multiprocessing import cpu_count

global device
USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")
#device = "cpu"

_save_root = os.path.dirname(os.path.abspath(__file__))
save_dir = os.path.join(_save_root, "processed_data", "output")
os.makedirs(save_dir, exist_ok=True)

outputDirPath = save_dir

def perf_measure(y_actual, y_hat):
    TP = 0
    FP = 0
    TN = 0
    FN = 0

    for i in range(len(y_hat)):
        if y_actual[i] == y_hat[i] and y_hat[i] == 1:
            TP += 1
        if y_hat[i] == 1 and y_actual[i] != y_hat[i]:
            FP += 1
        if y_actual[i] == y_hat[i] == 0:
            TN += 1
        if y_hat[i] == 0 and y_actual[i] != y_hat[i]:
            FN += 1

    return TP, FP, TN, FN


def find_optimal_cutoff(TPR, FPR, threshold):
    y = TPR - FPR
    youden_index = np.argmax(y)
    optimal_threshold = threshold[youden_index]
    point_for_optimal_threshold = [FPR[youden_index], TPR[youden_index]]
    return optimal_threshold, point_for_optimal_threshold

class Voc:
    def __init__(self, name):
        self.name = name
        self.trimmed = False
        self.word2index = {}
        self.word2count = {}
        # self.index2word = {PAD_tcoken: "PAD", SOS_token: "SOS", EOS_token: "EOS"}
        # self.num_words = 3  # Count SOS, EOS, PAD
        self.index2word = {}
        self.num_words = 3

    def addSentence(self, sentence):
        for word in sentence.split(' '):
            self.addWord(word)

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = int(word.split(".")[0])
            self.index2word[int(word.split(".")[0])] = word
            self.num_words += 1


######################################################################
# Now we can assemble our vocabulary and query/response sentence pairs.
# Before we are ready to use this data, we must perform some
# preprocessing.
#
# First, we must convert the Unicode strings to ASCII using
# ``unicodeToAscii``. Next, we should convert all letters to lowercase and
# trim all non-letter characters except for basic punctuation
# (``normalizeString``). Finally, to aid in training convergence, we will
# filter out sentences with length greater than the ``MAX_LENGTH``
# threshold (``filterPairs``).
#

#MAX_LENGTH = 10  # Maximum sentence length to consider
#MAX_LENGTH = 15  # Maximum sentence length to consider
MAX_LENGTH = 120  # Maximum sentence length to consider


# Turn a Unicode string to plain ASCII, thanks to
# https://stackoverflow.com/a/518232/2809427
def unicodeToAscii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
    )


# Lowercase, trim, and remove non-letter characters
def normalizeString(s):
    s = unicodeToAscii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s)
    s = re.sub(r"\s+", r" ", s).strip()
    return s


# Load/Assemble voc and pairs
# voc, pairs = loadPrepareData(inputDataWithoutTrushedFramesCsvPath, "DcmInputData")
# Print some pairs to validate
# print("\npairs:")
# for pair in pairs[:10]:
#    print(pair)
# for pair in pairs:
# print(pair)

######################################################################
# Another tactic that is beneficial to achieving faster convergence during
# training is trimming rarely used words out of our vocabulary. Decreasing
# the feature space will also soften the difficulty of the function that
# the model must learn to approximate. We will do this as a two-step
# process:
#
# 1) Trim words used under ``MIN_COUNT`` threshold using the ``voc.trim``
#    function.
#
# 2) Filter out pairs with trimmed words.
#
MIN_COUNT = 0

# def trimRareWords(voc, pairs, MIN_COUNT):
#    # Trim words used under the MIN_COUNT from the voc
#    #voc.trim(MIN_COUNT)
#    # Filter out pairs with trimmed words
#    keep_pairs = []
#    for pair in pairs:
#        input_sentence = pair[0]
#        output_sentence = pair[1]
#        keep_input = True
#        keep_output = True
#        # Check input sentence
#        for word in input_sentence.split(' '):
#            if word not in voc.word2index:
#                keep_input = False
#                break
#        # Check output sentence
#        for word in output_sentence.split(' '):
#            if word not in voc.word2index:
#                keep_output = False
#                break
#
#        # Only keep pairs that do not contain trimmed word(s) in their input or output sentence
#        if keep_input and keep_output:
#            keep_pairs.append(pair)
#
#    print("Trimmed from {} pairs to {}, {:.4f} of total".format(len(pairs), len(keep_pairs),
#                                                                len(keep_pairs) / len(pairs)))
#    return keep_pairs


# Trim voc and pairs
# pairs = trimRareWords(voc, pairs, MIN_COUNT)


######################################################################
# Prepare Data for Models
# -----------------------
#
# Although we have put a great deal of effort into preparing and massaging our
# data into a nice vocabulary object and list of sentence pairs, our models
# will ultimately expect numerical torch tensors as inputs. One way to
# prepare the processed data for the models can be found in the `seq2seq
# translation
# tutorial <https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html>`__.
# In that tutorial, we use a batch size of 1, meaning that all we have to
# do is convert the words in our sentence pairs to their corresponding
# indexes from the vocabulary and feed this to the models.
#
# However, if you’re interested in speeding up training and/or would like
# to leverage GPU parallelization capabilities, you will need to train
# with mini-batches.
#
# Using mini-batches also means that we must be mindful of the variation
# of sentence length in our batches. To accommodate sentences of different
# sizes in the same batch, we will make our batched input tensor of shape
# *(max_length, batch_size)*, where sentences shorter than the
# *max_length* are zero padded after an *EOS_token*.
#
# If we simply convert our English sentences to tensors by converting
# words to their indexes(\ ``indexesFromSentence``) and zero-pad, our
# tensor would have shape *(batch_size, max_length)* and indexing the
# first dimension would return a full sequence across all time-steps.
# However, we need to be able to index our batch along time, and across
# all sequences in the batch. Therefore, we transpose our input batch
# shape to *(max_length, batch_size)*, so that indexing across the first
# dimension returns a time step across all sentences in the batch. We
# handle this transpose implicitly in the ``zeroPadding`` function.
#
# .. figure:: /_static/img/chatbot/seq2seq_batches.png
#    :align: center
#    :alt: batches
#
# The ``inputVar`` function handles the process of converting sentences to
# tensor, ultimately creating a correctly shaped zero-padded tensor. It
# also returns a tensor of ``lengths`` for each of the sequences in the
# batch which will be passed to our decoder later.
#
# The ``outputVar`` function performs a similar function to ``inputVar``,
# but instead of returning a ``lengths`` tensor, it returns a binary mask
# tensor and a maximum target sentence length. The binary mask tensor has
# the same shape as the output target tensor, but every element that is a
# *PAD_token* is 0 and all others are 1.
#
# ``batch2TrainData`` simply takes a bunch of pairs and returns the input
# and target tensors using the aforementioned functions.
#




######################################################################
# Define Models
# -------------
#
# Seq2Seq Model
# ~~~~~~~~~~~~~
#
# The brains of our chatbot is a sequence-to-sequence (seq2seq) model. The
# goal of a seq2seq model is to take a variable-length sequence as an
# input, and return a variable-length sequence as an output using a
# fixed-sized model.
#
# `Sutskever et al. <https://arxiv.org/abs/1409.3215>`__ discovered that
# by using two separate recurrent neural nets together, we can accomplish
# this task. One RNN acts as an **encoder**, which encodes a variable
# length input sequence to a fixed-length context vector. In theory, this
# context vector (the final hidden layer of the RNN) will contain semantic
# information about the query sentence that is input to the bot. The
# second RNN is a **decoder**, which takes an input word and the context
# vector, and returns a guess for the next word in the sequence and a
# hidden state to use in the next iteration.
#
# .. figure:: /_static/img/chatbot/seq2seq_ts.png
#    :align: center
#    :alt: model
#
# Image source:
# https://jeddy92.github.io/JEddy92.github.io/ts_seq2seq_intro/
#


######################################################################
# Encoder
# ~~~~~~~
#
# The encoder RNN iterates through the input sentence one token
# (e.g. word) at a time, at each time step outputting an “output” vector
# and a “hidden state” vector. The hidden state vector is then passed to
# the next time step, while the output vector is recorded. The encoder
# transforms the context it saw at each point in the sequence into a set
# of points in a high-dimensional space, which the decoder will use to
# generate a meaningful output for the given task.
#
# At the heart of our encoder is a multi-layered Gated Recurrent Unit,
# invented by `Cho et al. <https://arxiv.org/pdf/1406.1078v3.pdf>`__ in
# 2014. We will use a bidirectional variant of the GRU, meaning that there
# are essentially two independent RNNs: one that is fed the input sequence
# in normal sequential order, and one that is fed the input sequence in
# reverse order. The outputs of each network are summed at each time step.
# Using a bidirectional GRU will give us the advantage of encoding both
# past and future contexts.
#
# Bidirectional RNN:
#
# .. figure:: /_static/img/chatbot/RNN-bidirectional.png
#    :width: 70%
#    :align: center
#    :alt: rnn_bidir
#
# Image source: https://colah.github.io/posts/2015-09-NN-Types-FP/
#
# Note that an ``embedding`` layer is used to encode our word indices in
# an arbitrarily sized feature space. For our models, this layer will map
# each word to a feature space of size *hidden_size*. When trained, these
# values should encode semantic similarity between similar meaning words.
#
# Finally, if passing a padded batch of sequences to an RNN module, we
# must pack and unpack padding around the RNN pass using
# ``nn.utils.rnn.pack_padded_sequence`` and
# ``nn.utils.rnn.pad_packed_sequence`` respectively.
#
# **Computation Graph:**
#
#    1) Convert word indexes to embeddings.
#    2) Pack padded batch of sequences for RNN module.
#    3) Forward pass through GRU.
#    4) Unpack padding.
#    5) Sum bidirectional GRU outputs.
#    6) Return output and final hidden state.
#
# **Inputs:**
#
# -  ``input_seq``: batch of input sentences; shape=\ *(max_length,
#    batch_size)*
# -  ``input_lengths``: list of sentence lengths corresponding to each
#    sentence in the batch; shape=\ *(batch_size)*
# -  ``hidden``: hidden state; shape=\ *(n_layers x num_directions,
#    batch_size, hidden_size)*
#
# **Outputs:**
#
# -  ``outputs``: output features from the last hidden layer of the GRU
#    (sum of bidirectional outputs); shape=\ *(max_length, batch_size,
#    hidden_size)*
# -  ``hidden``: updated hidden state from GRU; shape=\ *(n_layers x
#    num_directions, batch_size, hidden_size)*

'''class EncoderRNN(nn.Module):
    def __init__(self, hidden_size, n_layers=1, dropout=0.5):
        super(EncoderRNN, self).__init__()
        self.n_layers = n_layers
        self.hidden_size = hidden_size

        # Initialize GRU; the input_size and hidden_size params are both set to 'hidden_size'
        #   because our input size is a word embedding with number of features == hidden_size
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout), bidirectional=True)

    def forward(self, input_seq,hidden=None):

        inputSeqList = input_seq.tolist()
        packed = torch.tensor(inputSeqList)
        packed = packed.to(device)
        # Forward pass through GRU
        outputs, hidden = self.gru(packed, hidden)
        # Unpack padding
        #outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs)
        # Sum bidirectional GRU outputs
        outputs = outputs[:, :, :self.hidden_size] + outputs[:, :, self.hidden_size:]

        rnn_output = F.softmax(outputs, dim=1)
        rnn_output = rnn_output.argmax(dim=-1)

        return rnn_output, hidden'''

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class EncoderRNN(nn.Module):

    def __init__(self, hidden_size, n_layers=20, dropout=0.5):
        super(EncoderRNN, self).__init__()
        self.n_layers = n_layers
        self.hidden_size = hidden_size

        # 1D 卷积替代 BiGRU（在 seq_len 维度做局部建模）
        self.dropout = nn.Dropout(dropout)
        self.conv1 = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.conv2 = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.conv3 = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden_size)

        self.fc1 = nn.Linear(hidden_size, hidden_size)  # 可选：中间层
        self.relu = nn.ReLU()

        # 分类层，将 BiGRU 的输出映射到 1 维
        self.classifier = nn.Linear(hidden_size, 2)
        # 初始化权重
        self.init_weights()

    def init_weights(self):
        import torch.nn.init as init

        for m in [self.conv1, self.conv2, self.conv3]:
            init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0)

        init.xavier_uniform_(self.fc1.weight)
        self.fc1.bias.data.fill_(0)

        init.xavier_uniform_(self.classifier.weight)
        self.classifier.bias.data.fill_(0)



    def forward(self, input_seq, hidden=None):

        # input_seq shape: (batch, seq_len, feature_dim)
        # → 转成 (seq_len, batch, feature_dim)
        #input_seq = input_seq.transpose(0, 1)

        # 如果 input_seq 是二维张量（batch_size × hidden_size），需要扩展成 seq_len=1 的三维输入
        if input_seq.dim() == 2:
            input_seq = input_seq.unsqueeze(0)  # (1, batch, hidden_size)

        input_seq = input_seq.to(device)

        if input_seq.dim() != 3:
            raise ValueError(f"EncoderRNN forward 期望 input_seq 维度为 2/3，但得到 {input_seq.dim()}")

        # input_seq: (batch, seq_len, hidden) -> (batch, hidden, seq_len)
        x = input_seq.permute(0, 2, 1).contiguous()

        # 标准化：对每个通道在 (batch, seq_len) 上做归一化
        mean = x.mean(dim=(0, 2), keepdim=True)
        std = x.std(dim=(0, 2), keepdim=True)
        std = torch.where(std == 0, torch.tensor(1e-6, device=std.device, dtype=std.dtype), std)
        x = (x - mean) / std

        x = self.dropout(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.conv3(x)))

        # 聚合整个时间维度：比“只取最后一个时间步”更稳
        # （如果最后几个步是padding/缺失，取[-1]会导致表示几乎不随样本变化）
        final_output = x.mean(dim=2)  # (batch, hidden_size)

        # --- 非线性映射 ---
        x = self.fc1(final_output)  # 可选
        x = self.relu(x)  # ReLU 激活
        logits = self.classifier(x)

        return logits, None

    def encode_timesteps(self, input_seq, hidden=None):
        """
        每个时间步的 1D-CNN 隐表示（与 forward 中标准化一致），不经过 fc1 / classifier。
        返回 shape: (batch, seq_len, hidden_size)
        """
        if input_seq.dim() == 2:
            input_seq = input_seq.unsqueeze(0)
        input_seq = input_seq.to(device)
        if input_seq.dim() != 3:
            raise ValueError(f"EncoderRNN encode_timesteps 期望 input_seq 维度为 2/3，但得到 {input_seq.dim()}")

        x = input_seq.permute(0, 2, 1).contiguous()
        mean = x.mean(dim=(0, 2), keepdim=True)
        std = x.std(dim=(0, 2), keepdim=True)
        std = torch.where(std == 0, torch.tensor(1e-6, device=std.device, dtype=std.dtype), std)
        x = (x - mean) / std

        x = self.dropout(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.conv3(x)))

        return x.permute(0, 2, 1).contiguous()



######################################################################
# Decoder
# ~~~~~~~
#
# The decoder RNN generates the response sentence in a token-by-token
# fashion. It uses the encoder’s context vectors, and internal hidden
# states to generate the next word in the sequence. It continues
# generating words until it outputs an *EOS_token*, representing the end
# of the sentence. A common problem with a vanilla seq2seq decoder is that
# if we rely solely on the context vector to encode the entire input
# sequence’s meaning, it is likely that we will have information loss.
# This is especially the case when dealing with long input sequences,
# greatly limiting the capability of our decoder.
#
# To combat this, `Bahdanau et al. <https://arxiv.org/abs/1409.0473>`__
# created an “attention mechanism” that allows the decoder to pay
# attention to certain parts of the input sequence, rather than using the
# entire fixed context at every step.
#
# At a high level, attention is calculated using the decoder’s current
# hidden state and the encoder’s outputs. The output attention weights
# have the same shape as the input sequence, allowing us to multiply them
# by the encoder outputs, giving us a weighted sum which indicates the
# parts of encoder output to pay attention to. `Sean
# Robertson’s <https://github.com/spro>`__ figure describes this very
# well:
#
# .. figure:: /_static/img/chatbot/attn2.png
#    :align: center
#    :alt: attn2
#
# `Luong et al. <https://arxiv.org/abs/1508.04025>`__ improved upon
# Bahdanau et al.’s groundwork by creating “Global attention”. The key
# difference is that with “Global attention”, we consider all of the
# encoder’s hidden states, as opposed to Bahdanau et al.’s “Local
# attention”, which only considers the encoder’s hidden state from the
# current time step. Another difference is that with “Global attention”,
# we calculate attention weights, or energies, using the hidden state of
# the decoder from the current time step only. Bahdanau et al.’s attention
# calculation requires knowledge of the decoder’s state from the previous
# time step. Also, Luong et al. provides various methods to calculate the
# attention energies between the encoder output and decoder output which
# are called “score functions”:
#
# .. figure:: /_static/img/chatbot/scores.png
#    :width: 60%
#    :align: center
#    :alt: scores
#
# where :math:`h_t` = current target decoder state and :math:`\bar{h}_s` =
# all encoder states.
#
# Overall, the Global attention mechanism can be summarized by the
# following figure. Note that we will implement the “Attention Layer” as a
# separate ``nn.Module`` called ``Attn``. The output of this module is a
# softmax normalized weights tensor of shape *(batch_size, 1,
# max_length)*.
#
# .. figure:: /_static/img/chatbot/global_attn.png
#    :align: center
#    :width: 60%
#    :alt: global_attn
#


######################################################################
# Now that we have defined our attention submodule, we can implement the
# actual decoder model. For the decoder, we will manually feed our batch
# one time step at a time. This means that our embedded word tensor and
# GRU output will both have shape *(1, batch_size, hidden_size)*.
#
# **Computation Graph:**
#
#    1) Get embedding of current input word.
#    2) Forward through unidirectional GRU.
#    3) Calculate attention weights from the current GRU output from (2).
#    4) Multiply attention weights to encoder outputs to get new "weighted sum" context vector.
#    5) Concatenate weighted context vector and GRU output using Luong eq. 5.
#    6) Predict next word using Luong eq. 6 (without softmax).
#    7) Return output and final hidden state.
#
# **Inputs:**
#
# -  ``input_step``: one time step (one word) of input sequence batch;
#    shape=\ *(1, batch_size)*
# -  ``last_hidden``: final hidden layer of GRU; shape=\ *(n_layers x
#    num_directions, batch_size, hidden_size)*
# -  ``encoder_outputs``: encoder model’s output; shape=\ *(max_length,
#    batch_size, hidden_size)*
#
# **Outputs:**
#
# -  ``output``: softmax normalized tensor giving probabilities of each
#    word being the correct next word in the decoded sequence;
#    shape=\ *(batch_size, voc.num_words)*
# -  ``hidden``: final hidden state of GRU; shape=\ *(n_layers x
#    num_directions, batch_size, hidden_size)*
#

class LuongAttnDecoderRNN(nn.Module):
    def __init__(self, hidden_size, output_size, n_layers=1, dropout=0.1):
        super(LuongAttnDecoderRNN, self).__init__()

        # Keep for reference
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.dropout = dropout

        # Define layers
        self.embedding_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers, dropout=(0 if n_layers == 1 else dropout))
        self.concat = nn.Linear(hidden_size * 2, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, input_step, last_hidden, encoder_outputs):
        # Note: we run this one step (word) at a time
        # Get embedding of current input word
        # print("input_step.size:"+str(input_step.shape))
        # embedded = self.embedding(input_step)
        # embedded = input_step.expand(-1,-1,18)

        # newInputStepArray = np.array(newInputStepList)
        embedded = torch.tensor(input_step)
        #embedded = embedded.type(torch.FloatTensor)
        embedded = embedded.to(device)
        # embedded = torch.LongTensor(newInputStepList)
        # print("embedded:")
        # print(embedded)
        # print(embedded.shape)
        # embedded = self.embedding_dropout(embedded)
        # Forward through unidirectional GRU

        embedded = embedded.view(1, 1, -1)  # -> (seq_len=1, batch_size=1, input_size=embedding_dim)

        embedded = torch.tensor(embedded,dtype=torch.float)

        rnn_output, hidden = self.gru(embedded, last_hidden)


        #rnn_output = F.softmax(rnn_output, dim=1)
        #rnn_output = rnn_output.argmax(dim=-1)
        # Return output and final hidden state
        #return output, hidden
        return rnn_output, hidden


######################################################################
# Define Training Procedure
# -------------------------
#
# Masked loss
# ~~~~~~~~~~~
#
# Since we are dealing with batches of padded sequences, we cannot simply
# consider all elements of the tensor when calculating loss. We define
# ``maskNLLLoss`` to calculate our loss based on our decoder’s output
# tensor, the target tensor, and a binary mask tensor describing the
# padding of the target tensor. This loss function calculates the average
# negative log likelihood of the elements that correspond to a *1* in the
# mask tensor.
#

def maskNLLLoss(inp, target):
    targetList = target.tolist()
    inplist = inp.tolist()
    import torch
    newtarget = torch.tensor(targetList)
    #mask = mask.to(device)
    newtarget = newtarget.to(device)
    #scores, input = torch.max(inp, dim=1)
    #equal = torch.eq(input, newtarget)
    # equal = torch.tensor(equal, dtype=torch.float32)
    #equal = torch.as_tensor(equal, dtype=torch.float32)  # 修改张量类型转换方法，解云浩2021-09-08 20:50修改
    mask = torch.tensor(inp != 2)

    nTotal = torch.sum(mask, dtype=torch.long)
    #crossEntropy = -torch.log(torch.gather(inp, 1, newtarget.view(-1, 1)).squeeze(1))
    # mask_b = mask.type(torch.ByteTensor)
    #mask_b = mask.type(torch.ByteTensor).bool() # 转换为布尔类型，解云浩2021-09-08 20:50修改

    #from torchmetrics import MeanAbsolutePercentageError

    import torch.nn as nn
    import torch

    # 例如：样本中类别 0 有 90%，类别 1 有 10%
    # 那么反向设置权重，让较少的类（1类）获得更高权重
    class_weights = torch.tensor([1.0, 1.0]).to(device)  # 按需调整

    #criterion = nn.CrossEntropyLoss(weight=class_weights)

    criterion = nn.CrossEntropyLoss(weight=class_weights,ignore_index=2)

    inp = inp.float()



    loss = criterion(inp.view(-1, inp.shape[-1]), newtarget.view(-1))

    loss = loss.to(device)
    loss.requires_grad_(True)

    return loss, nTotal.item()


######################################################################
# Single training iteration
# ~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The ``train`` function contains the algorithm for a single training
# iteration (a single batch of inputs).
#
# We will use a couple of clever tricks to aid in convergence:
#
# -  The first trick is using **teacher forcing**. This means that at some
#    probability, set by ``teacher_forcing_ratio``, we use the current
#    target word as the decoder’s next input rather than using the
#    decoder’s current guess. This technique acts as training wheels for
#    the decoder, aiding in more efficient training. However, teacher
#    forcing can lead to model instability during inference, as the
#    decoder may not have a sufficient chance to truly craft its own
#    output sequences during training. Thus, we must be mindful of how we
#    are setting the ``teacher_forcing_ratio``, and not be fooled by fast
#    convergence.
#
# -  The second trick that we implement is **gradient clipping**. This is
#    a commonly used technique for countering the “exploding gradient”
#    problem. In essence, by clipping or thresholding gradients to a
#    maximum value, we prevent the gradients from growing exponentially
#    and either overflow (NaN), or overshoot steep cliffs in the cost
#    function.
#
# .. figure:: /_static/img/chatbot/grad_clip.png
#    :align: center
#    :width: 60%
#    :alt: grad_clip
#
# Image source: Goodfellow et al. *Deep Learning*. 2016. https://www.deeplearningbook.org/
#
# **Sequence of Operations:**
#
#    1) Forward pass entire input batch through encoder.
#    2) Initialize decoder inputs as SOS_token, and hidden state as the encoder's final hidden state.
#    3) Forward input batch sequence through decoder one time step at a time.
#    4) If teacher forcing: set next decoder input as the current target; else: set next decoder input as current decoder output.
#    5) Calculate and accumulate loss.
#    6) Perform backpropagation.
#    7) Clip gradients.
#    8) Update encoder and decoder model parameters.
#
#
# .. Note ::
#
#   PyTorch’s RNN modules (``RNN``, ``LSTM``, ``GRU``) can be used like any
#   other non-recurrent layers by simply passing them the entire input
#   sequence (or batch of sequences). We use the ``GRU`` layer like this in
#   the ``encoder``. The reality is that under the hood, there is an
#   iterative process looping over each time step calculating hidden states.
#   Alternatively, you can run these modules one time-step at a time. In
#   this case, we manually loop over the sequences during the training
#   process like we must do for the ``decoder`` model. As long as you
#   maintain the correct conceptual model of these modules, implementing
#   sequential models can be very straightforward.
#
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SeqDataset(Dataset):
    """X: (N, seq_len, n_channels); y: (N,); subject_id: (N,)"""

    def __init__(self, X, y, subject_id):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.subject_id = torch.as_tensor(np.asarray(subject_id), dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.subject_id[idx]

import ast
import torch
import re

def safe_parse_item(item, pad_value=2):
    try:
        # 直接是 int/float
        if isinstance(item, (int, float)):
            return int(item)

        # 转成字符串再判断
        s = str(item).strip()

        if s.startswith("<"):
            return 0  # 小于号 -> 最小保守值
        elif s.startswith(">"):
            s = s[1:]
            return int(float(s)) if s.replace('.', '', 1).isdigit() else pad_value
        elif re.fullmatch(r'-?\d+(\.\d+)?', s):  # 正常数字
            return int(float(s))
        else:
            return pad_value
    except:
        return pad_value

def preprocess_input(input_variable, pad_value=2, target_len=90):
    processed = []

    for row in input_variable:
        try:
            parsed = ast.literal_eval(row[0]) if isinstance(row, list) else []
            if not isinstance(parsed, list):
                parsed = []
        except Exception as e:
            print(f"[Parse Error] row: {row} -> {e}")
            parsed = []

        clean_row = [safe_parse_item(item) for item in parsed[:target_len]]
        processed.append(clean_row)

    return processed

from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# 数据：与 ju_data_fold_npz.py 生成的 fold_*_OUTCOME.npz 对齐
#   X_ts_* : (N, 30, 120)  30 个变量 × 120 时间步 → 模型需要 (N, 120, 30)
# 也可改为 ju_data_process3 的单文件 sepsis_with_lab_vital48h_30x120_stay.npz
#   （仅含 X_ts / OUTCOME / PATIENT_ID，需下面自行划分 train/test）
# 对 fold_1_OUTCOME.npz … fold_10_OUTCOME.npz 依次训练评估，指标汇总到 cv_10fold_outcome_metrics.csv
# ---------------------------------------------------------------------------
NPZ_ROOT = r"D:\Weng\ju\10 fold"
NPZ_NAME_TEMPLATE = "fold_{fold}_OUTCOME.npz"
# 若只需跑单个文件，可设 RUN_SINGLE_NPZ_PATH 非空，将跳过 10-fold 循环
RUN_SINGLE_NPZ_PATH = ""
# NPZ_ROOT = r"D:\Project\Work\postdoctor\project\research\weng\ju_data"

# 须与 Encoder 的 hidden_size 一致；此前 inspire 的 30_checkpoint.tar 实际按 36 通道训练，与 hidden_size=30 不可混载
#loadFilename = r"D:\Project\Work\postdoctor\project\research\weng\inspire\inspire\processed_data\output\cb_model\1_checkpoint.tar"

loadFilename = ""

# True：只加载权重并评估；无 loadFilename 时请设为 False 以免用随机权重当“测试”
ONLY_LOAD_AND_EVAL = False

#ONLY_LOAD_AND_EVAL = True

def _prepare_X_ts(arr: np.ndarray) -> np.ndarray:
    """npz 中 (N,30,120) 或 (N,1,120) → Encoder 输入 (N, seq_len, hidden_size)。"""
    x = np.asarray(arr, dtype=np.float32)
    # 训练前先把 NaN/inf 处理掉，避免 loss=nan
    x = np.nan_to_num(x, nan=2.0, posinf=2.0, neginf=2.0)
    if x.ndim == 3 and x.shape[1] == 30 and x.shape[2] == 120:
        return np.transpose(x, (0, 2, 1))
    if x.ndim == 3 and x.shape[1] == 1 and x.shape[2] == 120:
        return np.transpose(x, (0, 2, 1))
    if x.ndim == 3 and x.shape[2] == 30:
        return x
    raise ValueError(f"无法解析 X_ts 形状: {x.shape}，期望含 (30,120) 或 (1,120)")

# 数据加载、DataLoader 与按 fold 的训练/评估见脚本末尾主循环

def train(input_variable, target_variable, max_target_len, encoder, decoder,
          encoder_optimizer, decoder_optimizer, clip, scaler, max_length=MAX_LENGTH):
    # Zero gradients
    encoder_optimizer.zero_grad()
    decoder_optimizer.zero_grad()

    # Set device options
    if not isinstance(input_variable, torch.Tensor):
        input_variable = torch.tensor(input_variable)
    if not isinstance(target_variable, torch.Tensor):
        target_variable = torch.tensor(target_variable)

    # input: (batch, seq_len, feature_dim)
    input_variable = input_variable.to(device=device, dtype=torch.float32)
    input_variable = torch.nan_to_num(input_variable, nan=2.0, posinf=2.0, neginf=2.0)
    #target_variable_reversed = target_variable[::-1]
    # target: (batch,) labels in {0,1}
    target_variable = target_variable.to(device=device).view(-1).long()
    #target_variable_reversed = target_variable_reversed.to(device)
    #mask = mask.to(device)

    # Lengths for rnn packing should always be on the cp

    with autocast(device_type="cuda", enabled=torch.cuda.is_available()):
        # Forward pass through encoder (binary classification logits)
        logits, _ = encoder(input_variable)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
        criterion = nn.CrossEntropyLoss()
        loss = criterion(logits, target_variable)

    # Perform backpropatation
    #loss.backward()
    scaler.scale(loss).backward()

    # Clip gradients: gradients are modified in place
    _ = nn.utils.clip_grad_norm_(encoder.parameters(), clip)
    _ = nn.utils.clip_grad_norm_(decoder.parameters(), clip)

    # Adjust model weights
    #encoder_optimizer.step()
    #decoder_optimizer.step()
    scaler.step(encoder_optimizer)
    scaler.step(decoder_optimizer)
    scaler.update()
    return float(loss.detach().cpu().item())


######################################################################
# Training iterations
# ~~~~~~~~~~~~~~~~~~~
#
# It is finally time to tie the full training procedure together with the
# data. The ``trainIters`` function is responsible for running
# ``n_iterations`` of training given the passed models, optimizers, data,
# etc. This function is quite self explanatory, as we have done the heavy
# lifting with the ``train`` function.
#
# One thing to note is that when we save our model, we save a tarball
# containing the encoder and decoder state_dicts (parameters), the
# optimizers’ state_dicts, the loss, the iteration, etc. Saving the model
# in this way will give us the ultimate flexibility with the checkpoint.
# After loading a checkpoint, we will be able to use the model parameters
# to run inference, or we can continue training right where we left off.
#

def trainIters(model_name, encoder, decoder, encoder_optimizer, decoder_optimizer, encoder_n_layers,
               decoder_n_layers, save_dir, n_iteration, print_every, save_every, clip, loadFilename, scaler,
               dataloader_train):
    # Load batches for each iteration
    # training_batches = [batch2TrainData(voc, [random.choice(pairs) for _ in range(batch_size)])
    #                  for _ in range(n_iteration)]

    # Initializations
    print('Initializing ...')
    #start_iteration = initial_iteration
    start_iteration = 1
    print_loss = 0
    print_accuracy = 0
    if loadFilename:
        start_iteration = checkpoint['iteration'] + 1

    # Training loop
    print("Training...")
    #for iteration in range(start_iteration, end_iteration + 1):
    for iteration in range(start_iteration, n_iteration + 1):
        print("iteration: " + str(iteration))

        for src, tgt, subject_id in dataloader_train:



            input_variable = src
            target_variable = tgt

            #input_variable = [ast.literal_eval(s) for s in input_variable]

            input_variable = input_variable.float()

            max_target_len = 1



            loss = train(input_variable, target_variable, max_target_len, encoder,
                                   decoder, encoder_optimizer, decoder_optimizer, clip, scaler)

            print_loss += loss

            # Print progress
            if iteration % print_every == 0:
                print_loss_avg = print_loss / print_every
                print("Iteration: {}; Percent complete: {:.1f}%; Average loss: {:.4f}".format(iteration,
                                                                                              iteration / n_iteration * 100,
                                                                                              print_loss_avg))
                print_loss = 0

            #print(torch.cuda.memory_summary(device=None, abbreviated=False))

######################################################################
# Define Evaluation
# -----------------
#
# After training a model, we want to be able to talk to the bot ourselves.
# First, we must define how we want the model to decode the encoded input.
#
# Greedy decoding
# ~~~~~~~~~~~~~~~
#
# Greedy decoding is the decoding method that we use during training when
# we are **NOT** using teacher forcing. In other words, for each time
# step, we simply choose the word from ``decoder_output`` with the highest
# softmax value. This decoding method is optimal on a single time-step
# level.
#
# To facilitate the greedy decoding operation, we define a
# ``GreedySearchDecoder`` class. When run, an object of this class takes
# an input sequence (``input_seq``) of shape *(input_seq length, 1)*, a
# scalar input length (``input_length``) tensor, and a ``max_length`` to
# bound the response sentence length. The input sentence is evaluated
# using the following computational graph:
#
# **Computation Graph:**
#
#    1) Forward input through encoder model.
#    2) Prepare encoder's final hidden layer to be first hidden input to the decoder.
#    3) Initialize decoder's first input as SOS_token.
#    4) Initialize tensors to append decoded words to.
#    5) Iteratively decode one word token at a time:
#        a) Forward pass through decoder.
#        b) Obtain most likely word token and its softmax score.
#        c) Record token and score.
#        d) Prepare current token to be next decoder input.
#    6) Return collections of word tokens and scores.
#

import torch
import ast

import torch
import torch.nn.functional as F

class GreedySearchDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super(GreedySearchDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, dataloader_test):
        all_probs = []        # 存放预测概率
        all_targets = []      # 存放真实标签
        all_subject_ids = []  # 存放病人 ID

        self.encoder.eval()
        self.decoder.eval()

        with torch.no_grad():
            for input_seq, target_variable, subject_id_test in dataloader_test:
                # 转换到 tensor
                input_seq = input_seq.float().to(next(self.parameters()).device)
                input_seq = torch.nan_to_num(input_seq, nan=2.0, posinf=2.0, neginf=2.0)
                target_variable = target_variable.to(input_seq.device)

                # 前向传播：获得 logits
                logits, _ = self.encoder(input_seq)  # logits shape: [batch, 2]

                # 将 logits 转成概率
                probs = F.softmax(logits, dim=1)[:, 1]  # 取正类(死亡)的概率
                probs = torch.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)

                # 收集结果
                all_probs.extend(probs.detach().cpu().numpy())
                all_targets.extend(target_variable.cpu().numpy())
                sid = subject_id_test
                if torch.is_tensor(sid):
                    sid = sid.detach().cpu().numpy()
                all_subject_ids.extend(np.asarray(sid).reshape(-1).tolist())

        return all_probs, all_targets, all_subject_ids


import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    accuracy_score,
    f1_score,
    roc_curve,
)

ITEM_ORDER = [
    "albumin",
    "alt",
    "alp",
    "ast",
    "total_bilirubin",
    "calcium",
    "phosphorus",
    "potassium",
    "total_protein",
    "ptinr",
    "wbc",
    "lymphocyte",
    "hct",
    "hb",
    "bun",
    "seg",
    "chloride",
    "creatinine",
    "glucose",
    "sodium",
    "aptt",
    "platelet",
    "etco2",
    "hr",
    "o2",
    "rr",
    "spo2",
    "nibp_dbp",
    "nibp_mbp",
    "nibp_sbp",
]


def _ensure_30x120(sample_arr: np.ndarray) -> np.ndarray:
    """单个样本统一为 (30,120)。"""
    a = np.asarray(sample_arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"单样本维度错误：{a.shape}，期望二维 (30,120)/(120,30)")
    if a.shape == (30, 120):
        return a
    if a.shape == (120, 30):
        return a.T
    raise ValueError(f"单样本形状错误：{a.shape}，期望 (30,120)/(120,30)")


def _extract_fold_series_30x120(npz_obj) -> np.ndarray:
    """
    从单个 fold 的 npz 中提取时序数据并统一为 (N,30,120)。
    优先 2d_combined_list；若不存在则回退 X_ts_train/X_ts_test/X_ts。
    """
    if "2d_combined_list" in npz_obj.files:
        rows = []
        raw_list = npz_obj["2d_combined_list"]
        for item in raw_list:
            if isinstance(item, str):
                item = ast.literal_eval(item)
            rows.append(_ensure_30x120(item))
        if not rows:
            return np.zeros((0, 30, 120), dtype=np.float32)
        arr = np.stack(rows, axis=0).astype(np.float32)
        return np.nan_to_num(arr, nan=2.0, posinf=2.0, neginf=2.0)

    chunks = []
    for k in ("X_ts_train", "X_ts_test", "X_ts"):
        if k not in npz_obj.files:
            continue
        arr = np.asarray(npz_obj[k], dtype=np.float32)
        arr = np.nan_to_num(arr, nan=2.0, posinf=2.0, neginf=2.0)
        if arr.ndim != 3:
            continue
        if arr.shape[1] == 30 and arr.shape[2] == 120:
            chunks.append(arr)
        elif arr.shape[1] == 120 and arr.shape[2] == 30:
            chunks.append(np.transpose(arr, (0, 2, 1)))
    if not chunks:
        return np.zeros((0, 30, 120), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def export_10fold_item_stats_csv(npz_jobs, out_csv_path, item_order):
    """
    合并 fold1~10 后，按变量统计均值/标准差/最大值/最小值并输出 CSV。
    统计流程：
    1) 每个样本 (30,120) 先在 120 维求平均 -> (30,)
    2) 对所有样本在同一变量维上统计均值/标准差/最大值/最小值
    """
    all_chunks = []
    for _fold_k, _npz_path in npz_jobs:
        if not os.path.isfile(_npz_path):
            print(f"变量统计跳过 fold {_fold_k}：文件不存在 {_npz_path}")
            continue
        _z = np.load(_npz_path, allow_pickle=True)
        _arr = _extract_fold_series_30x120(_z)
        if _arr.size == 0:
            print(f"变量统计跳过 fold {_fold_k}：未找到可用时序数据")
            continue
        all_chunks.append(_arr)

    if not all_chunks:
        print("变量统计失败：未收集到任何 fold 的时序数据。")
        return

    merged = np.concatenate(all_chunks, axis=0)  # (N_all,30,120)
    # 在 120 维求均值时仅使用有效值：排除 0/2 及非有限值
    valid_mask = np.isfinite(merged) & (merged != 0) & (merged != 2)
    nonzero_count = np.sum(valid_mask, axis=2)  # (N_all,30)
    nonzero_sum = np.sum(np.where(valid_mask, merged, 0.0), axis=2)  # (N_all,30)
    merged_mean_120 = np.divide(
        nonzero_sum,
        nonzero_count,
        out=np.full_like(nonzero_sum, np.nan, dtype=np.float32),
        where=nonzero_count > 0,
    )  # (N_all,30)
    n_vars = merged.shape[1]
    labels = list(item_order[:n_vars]) + [f"var_{i+1:02d}" for i in range(len(item_order), n_vars)]

    rows = []
    for j in range(n_vars):
        vals = merged_mean_120[:, j]
        vals_valid = vals[np.isfinite(vals) & (vals != 0) & (vals != 2)]
        if vals_valid.size > 0:
            q1 = np.percentile(vals_valid, 1)
            q99 = np.percentile(vals_valid, 99)
            vals_filtered = np.where((vals_valid >= q1) & (vals_valid <= q99), vals_valid, np.nan)
            vals_in_range = vals_filtered[np.isfinite(vals_filtered)]
        else:
            vals_in_range = vals_valid
        std_j = float(np.std(vals_in_range, ddof=1)) if vals_in_range.size > 1 else float("nan")
        rows.append(
            {
                "变量名": labels[j],
                "均值": float(np.mean(vals_in_range)) if vals_in_range.size > 0 else float("nan"),
                "标准差": std_j,
                "最大值": float(np.max(vals_in_range)) if vals_in_range.size > 0 else float("nan"),
                "最小值": float(np.min(vals_in_range)) if vals_in_range.size > 0 else float("nan"),
            }
        )

    # 显式按 item_order 排序，确保最终 CSV 行顺序稳定且与变量顺序一致
    df_rows = pd.DataFrame(rows)
    order_map = {name: idx for idx, name in enumerate(item_order)}
    df_rows["_order"] = df_rows["变量名"].map(order_map).fillna(len(item_order)).astype(int)
    df_rows = df_rows.sort_values(["_order", "变量名"]).drop(columns=["_order"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    df_rows.to_csv(out_csv_path, index=False, encoding="utf-8-sig")
    print(f"已写入30变量统计表：{out_csv_path}")


class _ShapProbWrapper(nn.Module):
    """将 encoder 的二分类 logits 包装成正类概率，便于 SHAP 解释。"""

    def __init__(self, encoder_model: nn.Module):
        super().__init__()
        self.encoder_model = encoder_model

    def forward(self, x):
        logits, _ = self.encoder_model(x)
        probs = F.softmax(logits, dim=1)[:, 1:2]
        return probs


def _bootstrap_ci_mean(arr, n_bootstrap=1000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    means = []
    n = arr.size
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        means.append(float(arr[idx].mean()))
    means = np.asarray(means, dtype=np.float32)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def plot_shap_forest_for_timeseries(
    encoder_model,
    X_background,
    X_explain,
    save_path,
    item_order,
    max_bg=40,
    max_explain=80,
):
    """
    X_* shape: (N, 120, 30) 或 (N, 30, 120)
    内部统一成变量优先 (N, 30, 120)，再计算变量级森林图。
    """
    try:
        import shap
    except Exception as e:
        print(f"未安装 shap，跳过 SHAP 森林图：{e}")
        return

    if X_background is None or X_explain is None:
        print("X_background/X_explain 为空，跳过 SHAP 森林图。")
        return

    X_background = np.asarray(X_background, dtype=np.float32)
    X_explain = np.asarray(X_explain, dtype=np.float32)
    if X_background.ndim != 3 or X_explain.ndim != 3:
        print(f"SHAP 输入维度错误: bg={X_background.shape}, explain={X_explain.shape}")
        return
    # 统一成变量优先: (N, 30, 120)
    n_vars = len(item_order)
    if X_background.shape[1] == 120 and X_background.shape[2] == n_vars:
        X_background = np.transpose(X_background, (0, 2, 1))
    if X_explain.shape[1] == 120 and X_explain.shape[2] == n_vars:
        X_explain = np.transpose(X_explain, (0, 2, 1))

    if X_background.shape[1] != n_vars or X_explain.shape[1] != n_vars:
        print("变量数与 item_order 不一致，跳过 SHAP 森林图。")
        return

    bg_n = min(max_bg, len(X_background))
    ex_n = min(max_explain, len(X_explain))
    if bg_n == 0 or ex_n == 0:
        print("SHAP 样本数量不足，跳过 SHAP 森林图。")
        return

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_background), size=bg_n, replace=False)
    ex_idx = rng.choice(len(X_explain), size=ex_n, replace=False)
    bg_arr = np.nan_to_num(X_background[bg_idx], nan=2.0, posinf=2.0, neginf=2.0).astype(np.float32)
    ex_arr = np.nan_to_num(X_explain[ex_idx], nan=2.0, posinf=2.0, neginf=2.0).astype(np.float32)

    wrapped_model = _ShapProbWrapper(encoder_model).to(device).eval()
    # ---- 关键修正 ----
    # 不再在 3600 维（30x120）直接做 KernelSHAP，改为“变量级(30维)门控”：
    # 每个变量对应其完整 120 点轨迹，z_j in {0,1} 控制该变量使用 baseline 轨迹还是原始轨迹。
    # 这样得到的 SHAP 直接是每个变量的贡献，避免大规模零值退化。
    baseline_ts = np.mean(bg_arr, axis=0).astype(np.float32)  # (30,120)

    def _predict_prob_from_gate(z_gate, sample_ts):
        z_gate = np.asarray(z_gate, dtype=np.float32).reshape(-1, n_vars)  # (M,30)
        sample_ts = np.asarray(sample_ts, dtype=np.float32)  # (30,120)
        delta = sample_ts - baseline_ts
        # 还原轨迹：baseline + gate * delta
        recon = baseline_ts[None, :, :] + z_gate[:, :, None] * delta[None, :, :]  # (M,30,120)
        recon_model = np.transpose(recon, (0, 2, 1))  # -> (M,120,30)
        x = torch.tensor(recon_model, dtype=torch.float32, device=device)
        with torch.no_grad():
            prob = wrapped_model(x).detach().cpu().numpy().reshape(-1, 1)
        return prob

    # 每个样本单独做 30 维 KernelSHAP，稳定且解释语义正确
    bg_gate = np.zeros((1, n_vars), dtype=np.float32)
    x_gate = np.ones((1, n_vars), dtype=np.float32)
    sv_rows = []
    for i in range(ex_arr.shape[0]):
        sample_ts = ex_arr[i]
        explainer = shap.KernelExplainer(
            lambda zz, s=sample_ts: _predict_prob_from_gate(zz, s),
            bg_gate,
        )
        sv = explainer.shap_values(
            x_gate,
            nsamples=512,
            l1_reg=0.0,
            silent=True,
        )
        if isinstance(sv, list):
            sv = np.asarray(sv[0], dtype=np.float32)
        else:
            sv = np.asarray(sv, dtype=np.float32)
            if sv.ndim == 3 and sv.shape[-1] == 1:
                sv = sv[..., 0]
        sv = sv.reshape(-1, n_vars)
        sv_rows.append(sv[0])
    shap_var = np.asarray(sv_rows, dtype=np.float32)  # (N,30)
    explainer_name = "KernelExplainer-VariableGrouped(30)"

    if shap_var.ndim != 2 or shap_var.shape[1] != len(item_order):
        print(f"SHAP 输出维度异常: {shap_var.shape}，跳过绘图。")
        return

    var_abs = np.abs(shap_var)  # (N,30)

    means, ci_lows, ci_highs = [], [], []
    for j in range(var_abs.shape[1]):
        m, lo, hi = _bootstrap_ci_mean(var_abs[:, j], n_bootstrap=1000, seed=42 + j)
        means.append(m)
        ci_lows.append(lo)
        ci_highs.append(hi)

    means = np.asarray(means, dtype=np.float32)
    ci_lows = np.asarray(ci_lows, dtype=np.float32)
    ci_highs = np.asarray(ci_highs, dtype=np.float32)

    # 按重要性从高到低排序，森林图更易读
    order = np.argsort(means)[::-1]
    labels = [item_order[i] for i in order]
    m_sorted = means[order]
    lo_sorted = ci_lows[order]
    hi_sorted = ci_highs[order]
    xerr = np.vstack([m_sorted - lo_sorted, hi_sorted - m_sorted])

    plt.figure(figsize=(10, 12))
    y_pos = np.arange(len(labels))
    plt.errorbar(
        x=m_sorted,
        y=y_pos,
        xerr=xerr,
        fmt="o",
        color="tab:blue",
        ecolor="gray",
        capsize=3,
        markersize=4,
    )
    plt.yticks(y_pos, labels)
    plt.gca().invert_yaxis()
    plt.xlabel("Mean |SHAP| (aggregated over 120 timesteps)")
    plt.title("SHAP Forest Plot by Variable")
    plt.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"已写入 SHAP 森林图（{explainer_name}，变量优先 30x120）：{save_path}")


def plot_roc(y_true, y_prob, save_path=None):
    fpr, tpr, _thresholds = roc_curve(y_true, y_prob, pos_label=1)
    auc_score = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}", color='blue', lw=2)
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def compute_metrics(y_true, y_prob, verbose=False):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, pos_label=1)
    youden_index = tpr - fpr
    threshold = thresholds[np.argmax(youden_index)]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    auc = roc_auc_score(y_true, y_prob)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    if verbose:
        print(f"Best threshold = {threshold:.3f}")
    return auc, sensitivity, specificity, ppv, npv, acc, f1


def bootstrap_metrics(y_true, y_prob, n_bootstrap=2000, seed=42):
    np.random.seed(seed)
    aucs, sens, specs, ppvs, npvs, accs, f1s = [], [], [], [], [], [], []

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    for _ in range(n_bootstrap):
        indices = np.random.choice(len(y_true), size=len(y_true), replace=True)
        y_true_sample = y_true[indices]
        y_prob_sample = y_prob[indices]

        if len(np.unique(y_true_sample)) < 2:
            continue

        try:
            auc, se, sp, ppv, npv, acc, f1 = compute_metrics(
                y_true_sample, y_prob_sample, verbose=False
            )
            aucs.append(auc)
            sens.append(se)
            specs.append(sp)
            ppvs.append(ppv)
            npvs.append(npv)
            accs.append(acc)
            f1s.append(f1)
        except Exception as e:
            print("⚠️ Skip bootstrap due to error:", e)
            continue

    def mean_ci(arr):
        arr = np.array(arr)
        if len(arr) == 0:
            print("⚠️ Warning: Empty array in mean_ci()")
            return np.nan, (np.nan, np.nan)
        mean = np.nanmean(arr)
        lower = np.nanpercentile(arr, 2.5)
        upper = np.nanpercentile(arr, 97.5)
        return mean, (lower, upper)

    return {
        'AUC': mean_ci(aucs),
        'Sensitivity': mean_ci(sens),
        'Specificity': mean_ci(specs),
        'PPV': mean_ci(ppvs),
        'NPV': mean_ci(npvs),
        'Accuracy': mean_ci(accs),
        'F1-score': mean_ci(f1s),
    }


def fold_metrics_to_row(fold_k, boot_dict):
    """Bootstrap 均值与 95% CI，写入汇总表一行。"""
    row = {'fold': fold_k}
    for name in ('AUC', 'Sensitivity', 'Specificity', 'Accuracy'):
        mean, ci = boot_dict[name]
        row[f'{name}_mean'] = mean
        row[f'{name}_ci95_low'] = ci[0]
        row[f'{name}_ci95_high'] = ci[1]
    return row


def empty_fold_row(fold_k):
    row = {'fold': fold_k}
    for name in ('AUC', 'Sensitivity', 'Specificity', 'Accuracy'):
        row[f'{name}_mean'] = np.nan
        row[f'{name}_ci95_low'] = np.nan
        row[f'{name}_ci95_high'] = np.nan
    return row


# --- 十折汇总 → 论文表格用分块三列布局 CSV（原 format_cv_10fold_presentation.py）---
_CV_PRES_METRICS = [
    ("AUC (95% CI)", "AUC"),
    ("Sensitivity (95% CI)", "Sensitivity"),
    ("Specificity (95% CI)", "Specificity"),
    ("Accuracy (95% CI)", "Accuracy"),
]


def _cv_pres_fold_cell(row, prefix):
    m = row[f"{prefix}_mean"]
    lo = row[f"{prefix}_ci95_low"]
    hi = row[f"{prefix}_ci95_high"]
    return f"{m:.3f} (95% CI: {lo:.3f} ~ {hi:.3f})"


def _cv_pres_mean_only(df, prefix):
    return f"{df[f'{prefix}_mean'].mean():.3f}"


def _cv_pres_build_table(df):
    df = df.sort_values("fold").reset_index(drop=True)
    by_fold = {int(r["fold"]): r for _, r in df.iterrows()}

    rows = []
    title = (
        "CNN with Multiple Time Series of Regular Interval as Input to "
        "Inhospital Cause Death (MIMIC)."
    )
    rows.append([title, "", "", ""])

    blocks = [
        (1, 2, 3),
        (4, 5, 6),
        (7, 8, 9),
    ]
    for a, b, c in blocks:
        rows.append(["", f"Fold{a}", f"Fold{b}", f"Fold{c}"])
        for label, prefix in _CV_PRES_METRICS:
            row = [
                label,
                _cv_pres_fold_cell(by_fold[a], prefix),
                _cv_pres_fold_cell(by_fold[b], prefix),
                _cv_pres_fold_cell(by_fold[c], prefix),
            ]
            rows.append(row)

    rows.append(["", "Fold10", "Mean", ""])
    for label, prefix in _CV_PRES_METRICS:
        rows.append(
            [
                label,
                _cv_pres_fold_cell(by_fold[10], prefix),
                _cv_pres_mean_only(df, prefix),
                "",
            ]
        )

    return rows


def write_cv_10fold_presentation_csv(src_path, out_path=None):
    """读取 cv_10fold_outcome_metrics.csv，写出分块三列布局的 presentation CSV。"""
    if out_path is None:
        out_path = os.path.join(
            os.path.dirname(os.path.abspath(src_path)),
            "cv_10fold_outcome_metrics_presentation.csv",
        )
    df = pd.read_csv(src_path)
    if "fold" not in df.columns or len(df) < 10:
        print("跳过论文用三列表格：汇总行数不足或非十折。")
        return
    folds = set(int(x) for x in df["fold"].values)
    if folds != set(range(1, 11)):
        print("跳过论文用三列表格：fold 列非 1…10 完整十折。")
        return
    table = _cv_pres_build_table(df)
    out_df = pd.DataFrame(table)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_csv(out_path, index=False, header=False, encoding="utf-8-sig")
    print(f"已写入十折论文用表格：{out_path}")


######################################################################
# Evaluate my text
# ~~~~~~~~~~~~~~~~
#
# Now that we have our decoding method defined, we can write functions for
# evaluating a string input sentence. The ``evaluate`` function manages
# the low-level process of handling the input sentence. We first format
# the sentence as an input batch of word indexes with *batch_size==1*. We
# do this by converting the words of the sentence to their corresponding
# indexes, and transposing the dimensions to prepare the tensor for our
# models. We also create a ``lengths`` tensor which contains the length of
# our input sentence. In this case, ``lengths`` is scalar because we are
# only evaluating one sentence at a time (batch_size==1). Next, we obtain
# the decoded response sentence tensor using our ``GreedySearchDecoder``
# object (``searcher``). Finally, we convert the response’s indexes to
# words and return the list of decoded words.
#
# ``evaluateInput`` acts as the user interface for our chatbot. When
# called, an input text field will spawn in which we can enter our query
# sentence. After typing our input sentence and pressing *Enter*, our text
# is normalized in the same way as our training data, and is ultimately
# fed to the ``evaluate`` function to obtain a decoded output sentence. We
# loop this process, so we can keep chatting with our bot until we enter
# either “q” or “quit”.
#
# Finally, if a sentence is entered that contains a word that is not in
# the vocabulary, we handle this gracefully by printing an error message
# and prompting the user to enter another sentence.
#


# Configure models
model_name = 'cb_model'
#hidden_size = 500
#hidden_size = 50
# 与 NPZ 通道数一致：(batch, seq_len, 30)
hidden_size = 30
encoder_n_layers = 5
decoder_n_layers = 5
dropout = 0.5
# global checkpoint_iter
#checkpoint_iter = 25
# checkpoint_iter = 5000
'''loadFilename = os.path.join("D:\\Final\\20241222\\Output", "cb_model", "DcmInputData",
                            '5-5_1500'.format(encoder_n_layers, decoder_n_layers, hidden_size),
                            '25_checkpoint.tar'.format(checkpoint_iter))'''

# Configure training/optimization
clip = 50.0
teacher_forcing_ratio = 1.0

# teacher_forcing_ratio = 0
# learning_rate = 0.0001
learning_rate = 0.001

decoder_learning_ratio = 5.0
# n_iteration = 120
# ation = 1000
n_iteration = 30
#n_iteration = 560
# n_iteration = 700

# n_iteration = 300
# n_iteration = 4000
print_every = 1
# save_every = 1
save_every = 1

######################################################################
# Run Model
# ---------
#
# Finally, it is time to run our model!
#
# Regardless of whether we want to train or test the chatbot model, we
# must initialize the individual encoder and decoder models. In the
# following block, we set our desired configurations, choose to start from
# scratch or set a checkpoint to load from, and build and initialize the
# models. Feel free to play with different model configurations to
# optimize performance.
#


checkpoint = None
encoder_sd = decoder_sd = None
# Load model if a loadFilename is provided
if loadFilename:
    # If loading a model trained on GPU to CPU
    checkpoint = torch.load(loadFilename, map_location=torch.device('cpu'))
    encoder_sd = checkpoint['en']
    decoder_sd = checkpoint['de']
    encoder_optimizer_sd = checkpoint['en_opt']
    decoder_optimizer_sd = checkpoint['de_opt']
    embedding_sd = checkpoint['embedding']
    # voc.__dict__ = checkpoint['voc_dict']


def _load_state_dict_flexible(module, state_dict):
    try:
        module.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        from collections import OrderedDict
        new_sd = OrderedDict(
            (k.replace("module.", "", 1), v) for k, v in state_dict.items()
        )
        module.load_state_dict(new_sd, strict=True)


from sklearn.model_selection import train_test_split
from torch.utils.data import WeightedRandomSampler

if RUN_SINGLE_NPZ_PATH.strip():
    _npz_jobs = [(1, RUN_SINGLE_NPZ_PATH.strip())]
else:
    _npz_jobs = [
        (k, os.path.join(NPZ_ROOT, NPZ_NAME_TEMPLATE.format(fold=k)))
        for k in range(1, 11)
    ]

_item_stats_csv = os.path.join(save_dir, "ju_10fold_30vars_stats.csv")
export_10fold_item_stats_csv(
    npz_jobs=_npz_jobs,
    out_csv_path=_item_stats_csv,
    item_order=ITEM_ORDER,
)

_summary_rows = []

for _fold_k, _NPZ_PATH in _npz_jobs:
    _fold_save_dir = (
        save_dir
        if RUN_SINGLE_NPZ_PATH.strip()
        else os.path.join(save_dir, f"fold_{_fold_k}")
    )
    os.makedirs(_fold_save_dir, exist_ok=True)

    if not os.path.isfile(_NPZ_PATH):
        print(f"跳过 fold {_fold_k}：文件不存在 {_NPZ_PATH}")
        if not RUN_SINGLE_NPZ_PATH.strip():
            _summary_rows.append(empty_fold_row(_fold_k))
        continue

    print(f"\n========== fold {_fold_k} | {_NPZ_PATH} ==========\n")

    _z = np.load(_NPZ_PATH, allow_pickle=True)
    if "X_ts_train" in _z.files:
        X_train = _prepare_X_ts(_z["X_ts_train"])
        X_test = _prepare_X_ts(_z["X_ts_test"])
        y_train = np.asarray(_z["y_train"]).reshape(-1).astype(np.int64)
        y_test = np.asarray(_z["y_test"]).reshape(-1).astype(np.int64)
        if "PATIENT_ID_train" in _z.files:
            pid_train = np.asarray(_z["PATIENT_ID_train"]).reshape(-1)
            pid_test = np.asarray(_z["PATIENT_ID_test"]).reshape(-1)
        else:
            pid_train = np.arange(len(X_train), dtype=np.int64)
            pid_test = np.arange(len(X_test), dtype=np.int64)
    else:
        X_all = _prepare_X_ts(_z["X_ts"])
        y_all = np.asarray(_z["OUTCOME"]).reshape(-1).astype(np.int64)
        pid_all = np.asarray(_z["PATIENT_ID"]).reshape(-1)
        X_train, X_test, y_train, y_test, pid_train, pid_test = train_test_split(
            X_all, y_all, pid_all, test_size=0.2, random_state=42, stratify=y_all
        )

    X_eval = np.concatenate([X_train, X_test], axis=0)
    y_eval = np.concatenate([y_train, y_test], axis=0)
    pid_eval = np.concatenate(
        [np.asarray(pid_train).reshape(-1), np.asarray(pid_test).reshape(-1)], axis=0
    )
    X_test_df = pd.DataFrame({"PATIENT_ID": pid_eval})
    y_test_df = pd.DataFrame({"OUTCOME": y_eval})

    _dataset = SeqDataset(X_train, y_train, pid_train)
    _labels = torch.tensor(y_train, dtype=torch.long)
    _class_sample_count = torch.tensor(
        [(_labels == t).sum().float() for t in torch.unique(_labels)]
    )
    _weights = 1.0 / _class_sample_count
    _samples_weights = _weights[_labels]
    _sampler = WeightedRandomSampler(
        _samples_weights, len(_samples_weights), replacement=True
    )
    dataloader_train = DataLoader(
        _dataset, batch_size=32, sampler=_sampler, drop_last=True
    )
    dataset_test = SeqDataset(X_eval, y_eval, pid_eval)
    dataloader_test = DataLoader(
        dataset_test, batch_size=32, shuffle=False, drop_last=False
    )

    print('Building encoder and decoder ...')
    encoder = EncoderRNN(hidden_size, encoder_n_layers, dropout)
    decoder = LuongAttnDecoderRNN(hidden_size, 2, decoder_n_layers, dropout)
    encoder = encoder.to(device)
    decoder = decoder.to(device)
    if encoder_sd is not None and decoder_sd is not None:
        _load_state_dict_flexible(encoder, encoder_sd)
        _load_state_dict_flexible(decoder, decoder_sd)
        print('已从 checkpoint 载入 encoder / decoder 权重')
    print('Models built and ready to go!')

    if not ONLY_LOAD_AND_EVAL:
        encoder.train()
        decoder.train()
        print('Building optimizers ...')
        encoder_optimizer = optim.Adam(encoder.parameters(), lr=learning_rate)
        decoder_optimizer = optim.Adam(
            decoder.parameters(), lr=learning_rate * decoder_learning_ratio
        )
        if torch.cuda.is_available():
            for state in encoder_optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.cuda()
            for state in decoder_optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.cuda()
        scaler = GradScaler(device="cuda", enabled=torch.cuda.is_available())
        print("Starting Training!")
        trainIters(
            model_name,
            encoder,
            decoder,
            encoder_optimizer,
            decoder_optimizer,
            encoder_n_layers,
            decoder_n_layers,
            _fold_save_dir,
            n_iteration,
            print_every,
            save_every,
            clip,
            loadFilename,
            scaler,
            dataloader_train,
        )
    else:
        print("ONLY_LOAD_AND_EVAL=True：跳过训练，使用已载入权重直接评估")

    encoder.eval()
    decoder.eval()
    searcher = GreedySearchDecoder(encoder, decoder)
    subject_losses, subject_target, subject_id_test_all = searcher(dataloader_test)
    plot_shap_forest_for_timeseries(
        encoder_model=encoder,
        X_background=X_train,
        X_explain=X_eval,
        save_path=os.path.join(_fold_save_dir, "shap_forest_plot.png"),
        item_order=ITEM_ORDER,
    )

    print("SHAP 完成，开始写入评分与标签对齐结果...")
    _scores_path = os.path.join(_fold_save_dir, "scores_accuracy.csv")
    with open(_scores_path, 'w', newline='') as scores_accuracy:
        scores_accuracy_Writer = csv.writer(scores_accuracy)
        scores_accuracy_Writer.writerow(('PATIENT_ID', 'Scores'))
        for i in range(len(subject_id_test_all)):
            sid = subject_id_test_all[i]
            sid = sid.item() if torch.is_tensor(sid) else sid
            scores_accuracy_Writer.writerow((sid, subject_losses[i]))

    scores_accuracy_csv = pd.read_csv(_scores_path, encoding="gb18030")
    labeled_zhu_x = X_test_df
    labeled_zhu_y = y_test_df
    _results_path = os.path.join(_fold_save_dir, "results.csv")
    if len(scores_accuracy_csv) > 0 and len(labeled_zhu_x) > 0:
        # 用向量化 merge 替代 O(N*M) 双重循环，避免在大样本下看起来“卡住”
        score_df = scores_accuracy_csv.copy()
        score_df["PATIENT_ID"] = score_df["PATIENT_ID"].astype(str)
        label_df = pd.DataFrame({
            "PATIENT_ID": labeled_zhu_x["PATIENT_ID"].astype(str),
            "labeled": labeled_zhu_y["OUTCOME"].values,
        })
        merged = score_df.merge(label_df, on="PATIENT_ID", how="inner")
        merged = merged.rename(columns={"PATIENT_ID": "subject_id"})
        merged[["subject_id", "Scores", "labeled"]].to_csv(
            _results_path, index=False, encoding="gb18030"
        )
    else:
        pd.DataFrame(columns=["subject_id", "Scores", "labeled"]).to_csv(
            _results_path, index=False, encoding="gb18030"
        )
    print(f"已写入匹配结果：{_results_path}")

    results_dataframe = pd.read_csv(_results_path, encoding="gb18030")
    results_dataframe.to_csv(
        os.path.join(_fold_save_dir, "results_average.csv"), encoding="gb18030"
    )

    y_true = np.asarray(subject_target, dtype=np.int64).reshape(-1)
    y_probs = np.asarray(subject_losses, dtype=np.float32).reshape(-1)
    _valid = np.isfinite(y_probs) & np.isfinite(y_true)
    y_true = y_true[_valid]
    y_probs = y_probs[_valid]

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        print("有效评估样本不足或仅单一类别，跳过 ROC/Bootstrap 统计。")
        _summary_rows.append(empty_fold_row(_fold_k))
    else:
        compute_metrics(y_true, y_probs, verbose=True)
        print("开始 Bootstrap 统计（n_bootstrap=2000），该步骤可能耗时较长...")
        boot_results = bootstrap_metrics(y_true, y_probs, n_bootstrap=2000)
        for name, (mean, ci) in boot_results.items():
            print(f"{name}: {mean:.3f} (95% CI: {ci[0]:.3f} ~ {ci[1]:.3f})")
        plot_roc(
            y_true,
            y_probs,
            save_path=os.path.join(_fold_save_dir, "roc_curve.png"),
        )
        _summary_rows.append(fold_metrics_to_row(_fold_k, boot_results))

_summary_csv_path = os.path.join(save_dir, "cv_10fold_outcome_metrics.csv")
if _summary_rows:
    pd.DataFrame(_summary_rows).to_csv(
        _summary_csv_path, index=False, encoding="utf-8-sig"
    )
    print(f"\n已写入十折汇总指标：{_summary_csv_path}")
    if not RUN_SINGLE_NPZ_PATH.strip():
        write_cv_10fold_presentation_csv(_summary_csv_path)
