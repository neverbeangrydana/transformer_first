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
import ast
import unicodedata
import codecs
from io import open
import itertools
import math
import pandas as pd
from torch.cuda.amp import autocast as autocast, GradScaler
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

save_dir = r"D:\my_code\processed_data\output rnn ju"

outputDirPath = save_dir

# 原 data_final.csv 仅作占位，未在下游使用；若需 CSV 请自行 read_csv 并接入逻辑。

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

        # Bidirectional GRU
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout), bidirectional=True)

        self.fc1 = nn.Linear(hidden_size, hidden_size)  # 可选：中间层
        self.relu = nn.ReLU()

        # 分类层，将 BiGRU 的输出映射到 1 维
        self.classifier = nn.Linear(hidden_size, 2)
        # 初始化权重
        self.init_weights()

    def init_weights(self):
        # 初始化 GRU 参数
        import torch.nn.init as init
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        # 初始化 Linear 分类层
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

        input_seq = input_seq.transpose(0, 1)

        def standardize_tensor(input_seq):
            # 计算在 seq_len 和 batch_size 上的均值和标准差
            mean = input_seq.mean(dim=(0, 1), keepdim=True)
            std = input_seq.std(dim=(0, 1), keepdim=True)
            std[std == 0] = 1e-6
            return (input_seq - mean) / std

        mean = input_seq.mean(dim=0, keepdim=True)
        std = input_seq.std(dim=0, keepdim=True)
        std[std == 0] = 1e-6
        input_seq = (input_seq - mean) / std

        #input_seq = standardize_tensor(input_seq)

        # 通过 GRU
        outputs, hidden = self.gru(input_seq, hidden)  # outputs: (seq_len, batch, hidden*2)

        # 双向 GRU 输出拼接，需要合并两个方向
        outputs = outputs[:, :, :self.hidden_size] + outputs[:, :, self.hidden_size:]  # (seq_len, batch, hidden)

        # 我们取最后一层输出的最后一个时间步（或直接平均/池化）
        final_output = outputs[-1]  # (batch, hidden_size)

        # --- 非线性映射 ---
        x = self.fc1(final_output)  # 可选
        x = self.relu(x)  # ReLU 激活
        logits = self.classifier(x)

        return logits, hidden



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

def preprocess_input(input_variable, pad_value=2, target_len=120):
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

from torch.utils.data import DataLoader, WeightedRandomSampler

# ---------------------------------------------------------------------------
# 数据：ju_data_fold_npz 等生成的 fold_*_OUTCOME.npz（fold_1 … fold_10）
#   X_ts_* : (N, 30, 120) → Encoder 输入 (N, seq_len=120, feature_dim=30)
# 或单文件含 X_ts / OUTCOME / PATIENT_ID 时由 train_test_split 划分
# ---------------------------------------------------------------------------
NPZ_ROOT = r"D:\\Weng\\ju\\10 fold"
NPZ_NAME_TEMPLATE = "fold_{fold}_OUTCOME.npz"
RUN_SINGLE_NPZ_PATH = ""

def _prepare_X_ts(arr: np.ndarray) -> np.ndarray:
    """npz 中 (N,30,120) 或 (N,1,120) → (N, seq_len, n_channels)。"""
    x = np.asarray(arr, dtype=np.float32)
    x = np.nan_to_num(x, nan=2.0, posinf=2.0, neginf=2.0)
    if x.ndim == 3 and x.shape[1] == 30 and x.shape[2] == 120:
        return np.transpose(x, (0, 2, 1))
    if x.ndim == 3 and x.shape[1] == 1 and x.shape[2] == 120:
        return np.transpose(x, (0, 2, 1))
    if x.ndim == 3 and x.shape[2] == 30:
        return x
    raise ValueError(f"无法解析 X_ts 形状: {x.shape}，期望含 (30,120) 或 (1,120)")

from sklearn.model_selection import train_test_split

def train(input_variable, target_variable, max_target_len, encoder, decoder,
          encoder_optimizer, decoder_optimizer, clip, scaler, max_length=MAX_LENGTH):
    # Zero gradients
    encoder_optimizer.zero_grad()
    decoder_optimizer.zero_grad()

    # Set device options
    input_variable = torch.tensor(input_variable)
    target_variable = torch.tensor(target_variable)
    input_variable = input_variable.to(device)
    #target_variable_reversed = target_variable[::-1]
    target_variable = target_variable.to(device)
    #target_variable_reversed = target_variable_reversed.to(device)
    #mask = mask.to(device)

    # Lengths for rnn packing should always be on the cp

    # Initialize variables
    loss = 0
    accuracy = 0
    print_losses = []
    print_accuracy = []
    n_totals = 0

    with autocast():
        # Forward pass through encoder
        encoder_outputs, encoder_hidden = encoder(input_variable)
        encoder_outputs = encoder_outputs.to(device)

        use_teacher_forcing = True

        # Forward batch of sequences through decoder one time step at a time
        if use_teacher_forcing:

            mask_loss, nTotal = maskNLLLoss(encoder_outputs, target_variable)
            loss += mask_loss
            print_losses.append(mask_loss.item() * nTotal)

            n_totals += nTotal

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
    #return sum(print_losses) / n_totals, sum(print_accuracy_normalize) / n_totals
    #return sum(print_losses) / n_totals, (sum(print_accuracy) / n_totals)/max(print_accuracy)
    return sum(print_losses) / n_totals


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

        for src, tgt, _pid in dataloader_train:



            input_variable = src
            target_variable = tgt

            #input_variable = [ast.literal_eval(s) for s in input_variable]

            input_variable = torch.tensor(input_variable, dtype=torch.float)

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
        all_probs = []
        all_targets = []
        all_subject_ids = []

        self.encoder.eval()
        self.decoder.eval()

        with torch.no_grad():
            for batch in dataloader_test:
                input_seq, target_variable, subject_id_test = batch
                input_seq = input_seq.float().to(next(self.parameters()).device)
                input_seq = torch.nan_to_num(input_seq, nan=2.0, posinf=2.0, neginf=2.0)
                target_variable = target_variable.to(input_seq.device)

                logits, _ = self.encoder(input_seq)
                probs = F.softmax(logits, dim=1)[:, 1]
                probs = torch.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)

                all_probs.extend(probs.detach().cpu().numpy())
                all_targets.extend(target_variable.cpu().numpy())
                sid = subject_id_test
                if torch.is_tensor(sid):
                    sid = sid.detach().cpu().numpy()
                all_subject_ids.extend(np.asarray(sid).reshape(-1).tolist())

        return all_probs, all_targets, all_subject_ids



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

import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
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

    df_rows = pd.DataFrame(rows)
    order_map = {name: idx for idx, name in enumerate(item_order)}
    df_rows["_order"] = df_rows["变量名"].map(order_map).fillna(len(item_order)).astype(int)
    df_rows = df_rows.sort_values(["_order", "变量名"]).drop(columns=["_order"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    df_rows.to_csv(out_csv_path, index=False, encoding="utf-8-sig")
    print(f"已写入30变量统计表：{out_csv_path}")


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
    if verbose:
        print(f"Best threshold = {threshold:.3f}")
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    auc = roc_auc_score(y_true, y_prob)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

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


_RNN_PRES_METRICS = [
    ("AUC (95% CI)", "AUC"),
    ("Sensitivity (95% CI)", "Sensitivity"),
    ("Specificity (95% CI)", "Specificity"),
    ("Accuracy (95% CI)", "Accuracy"),
]


def _rnn_pres_fold_cell(row, prefix):
    m = row[f"{prefix}_mean"]
    lo = row[f"{prefix}_ci95_low"]
    hi = row[f"{prefix}_ci95_high"]
    return f"{m:.3f} (95% CI: {lo:.3f} ~ {hi:.3f})"


def _rnn_pres_mean_only(df, prefix):
    return f"{df[f'{prefix}_mean'].mean():.3f}"


def _rnn_pres_build_table(df):
    df = df.sort_values("fold").reset_index(drop=True)
    by_fold = {int(r["fold"]): r for _, r in df.iterrows()}

    rows = []
    title = (
        "RNN with Multiple Time Series of Regular Interval as Input to "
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
        for label, prefix in _RNN_PRES_METRICS:
            row = [
                label,
                _rnn_pres_fold_cell(by_fold[a], prefix),
                _rnn_pres_fold_cell(by_fold[b], prefix),
                _rnn_pres_fold_cell(by_fold[c], prefix),
            ]
            rows.append(row)

    rows.append(["", "Fold10", "Mean", ""])
    for label, prefix in _RNN_PRES_METRICS:
        rows.append(
            [
                label,
                _rnn_pres_fold_cell(by_fold[10], prefix),
                _rnn_pres_mean_only(df, prefix),
                "",
            ]
        )

    return rows


def write_rnn_10fold_presentation_csv(src_path, out_path=None):
    if out_path is None:
        out_path = os.path.join(
            os.path.dirname(os.path.abspath(src_path)),
            "RNN_10fold_outcome_metrics_presentation.csv",
        )
    df = pd.read_csv(src_path)
    if "fold" not in df.columns or len(df) < 10:
        print("跳过论文用三列表格：汇总行数不足或非十折。")
        return
    folds = set(int(x) for x in df["fold"].values)
    if folds != set(range(1, 11)):
        print("跳过论文用三列表格：fold 列非 1…10 完整十折。")
        return
    table = _rnn_pres_build_table(df)
    out_df = pd.DataFrame(table)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out_df.to_csv(out_path, index=False, header=False, encoding="utf-8-sig")
    print(f"已写入十折论文用表格：{out_path}")


# Configure models
model_name = 'cb_model'
hidden_size = 30
encoder_n_layers = 5
decoder_n_layers = 5
dropout = 0.5

loadFilename = ""

clip = 50.0
teacher_forcing_ratio = 1.0
learning_rate = 0.001
decoder_learning_ratio = 5.0
n_iteration = 20
print_every = 1
save_every = 1

checkpoint = None
encoder_sd = decoder_sd = None
if loadFilename:
    checkpoint = torch.load(loadFilename, map_location=torch.device('cpu'))
    encoder_sd = checkpoint['en']
    decoder_sd = checkpoint['de']


def _load_state_dict_flexible(module, state_dict):
    try:
        module.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        from collections import OrderedDict
        new_sd = OrderedDict(
            (k.replace("module.", "", 1), v) for k, v in state_dict.items()
        )
        module.load_state_dict(new_sd, strict=True)


if RUN_SINGLE_NPZ_PATH.strip():
    _npz_jobs = [(1, RUN_SINGLE_NPZ_PATH.strip())]
else:
    _npz_jobs = [
        (k, os.path.join(NPZ_ROOT, NPZ_NAME_TEMPLATE.format(fold=k)))
        for k in range(1, 11)
    ]

_summary_rows = []
_summary_csv_path = os.path.join(save_dir, "RNN_10fold_outcome_metrics.csv")


def _flush_rnn_summary_csv():
    """每折结束后写入，避免中途崩溃导致整表未落盘。"""
    if not _summary_rows:
        return
    os.makedirs(save_dir, exist_ok=True)
    pd.DataFrame(_summary_rows).to_csv(
        _summary_csv_path, index=False, encoding="utf-8-sig"
    )
    print(f"已更新汇总 CSV：{_summary_csv_path}（当前 {len(_summary_rows)} 折）")


for _fold_k, _NPZ_PATH in _npz_jobs:
    try:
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
                _flush_rnn_summary_csv()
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
        try:
            scaler = GradScaler(device="cuda", enabled=torch.cuda.is_available())
        except TypeError:
            scaler = GradScaler()
    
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
    
        encoder.eval()
        decoder.eval()
        searcher = GreedySearchDecoder(encoder, decoder)
        subject_losses, subject_target, subject_id_test_all = searcher(dataloader_test)
    
        _scores_path = os.path.join(_fold_save_dir, "scores_accuracy.csv")
        with open(_scores_path, 'w', newline='') as scores_accuracy:
            scores_accuracy_Writer = csv.writer(scores_accuracy)
            scores_accuracy_Writer.writerow(('PATIENT_ID', 'Scores'))
            for i in range(len(subject_id_test_all)):
                sid = subject_id_test_all[i]
                sid = sid.item() if torch.is_tensor(sid) else sid
                scores_accuracy_Writer.writerow((sid, subject_losses[i]))
    
        y_true = np.asarray(subject_target, dtype=np.int64).reshape(-1)
        y_probs = np.asarray(subject_losses, dtype=np.float32).reshape(-1)
        _valid = np.isfinite(y_probs) & np.isfinite(y_true)
        y_true = y_true[_valid]
        y_probs = y_probs[_valid]
    
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            print("有效评估样本不足或仅单一类别，跳过 ROC/Bootstrap 统计。")
            _summary_rows.append(empty_fold_row(_fold_k))
            _flush_rnn_summary_csv()
        else:
            compute_metrics(y_true, y_probs, verbose=True)
            boot_results = bootstrap_metrics(y_true, y_probs, n_bootstrap=2000)
            for name, (mean, ci) in boot_results.items():
                print(f"fold{_fold_k} {name}: {mean:.3f} (95% CI: {ci[0]:.3f} ~ {ci[1]:.3f})")
            plot_roc(
                y_true,
                y_probs,
                save_path=os.path.join(_fold_save_dir, "roc_curve.png"),
            )
            _summary_rows.append(fold_metrics_to_row(_fold_k, boot_results))
            _flush_rnn_summary_csv()

    except Exception as _fold_exc:
        import traceback
        traceback.print_exc()
        print(f"fold {_fold_k} 运行失败，已写入该折空指标并继续：{_fold_exc}")
        _summary_rows.append(empty_fold_row(_fold_k))
        _flush_rnn_summary_csv()

if _summary_rows:
    _flush_rnn_summary_csv()
    print(f"\n十折汇总已完成：{_summary_csv_path}")
    _item_stats_csv_path = os.path.join(save_dir, "RNN_10fold_item_stats.csv")
    export_10fold_item_stats_csv(_npz_jobs, _item_stats_csv_path, ITEM_ORDER)
    if not RUN_SINGLE_NPZ_PATH.strip():
        write_rnn_10fold_presentation_csv(_summary_csv_path)
else:
    print("警告：无任何折结果，未生成 RNN_10fold_outcome_metrics.csv")
