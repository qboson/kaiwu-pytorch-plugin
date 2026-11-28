"""Trainable GCN encoders and a native KPP RBM classifier."""

import torch
from torch import nn
from torch.nn import functional

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


class GraphConvolution(nn.Module):
    """Kipf-Welling graph convolution with a pre-normalized sparse adjacency."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, features, adjacency):
        """Propagate projected node features without a dense N-by-N matrix."""
        return torch.sparse.mm(adjacency, self.linear(features)) + self.bias


class NodeClassifier(nn.Module):
    """Two-layer GCN with an optional KPP RBM residual classification head.

    The RBM receives probabilities in [0, 1] from a projection of GCN features. Its
    hidden conditional mean is differentiable, so cross entropy trains both
    graph layers and the RBM's hidden bias/couplings. The separate sampled
    energy objective trains the RBM on detached Bernoulli node observations.
    """

    def __init__(self, in_features, num_classes, hidden=64, embedding=16,
                 rbm_hidden=16, dropout=0.5, use_rbm=False):
        super().__init__()
        self.first = GraphConvolution(in_features, hidden)
        self.dropout = dropout
        self.second = GraphConvolution(hidden, num_classes)
        self.rbm = None
        self.classifier = None
        self.visible_projection = None
        if use_rbm:
            self.visible_projection = nn.Linear(hidden, embedding)
            self.rbm = RestrictedBoltzmannMachine(embedding, rbm_hidden, device="cpu")
            nn.init.xavier_uniform_(self.rbm.quadratic_coef)
            self.classifier = nn.Linear(rbm_hidden, num_classes)
            # Start with the direct GCN logits, then learn the residual branch.
            nn.init.zeros_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)

    def forward(self, features, adjacency):
        """Return node logits and optional RBM-visible probabilities."""
        hidden = functional.relu(self.first(features, adjacency))
        hidden = functional.dropout(hidden, p=self.dropout, training=self.training)
        output = self.second(hidden, adjacency)
        if self.rbm is None:
            return output, None
        visible = torch.sigmoid(self.visible_projection(hidden))
        state = self.rbm.get_hidden(visible, requires_grad=True)
        logits = output + self.classifier(state[:, self.rbm.num_visible:])
        return logits, visible


def sampled_energy_loss(rbm, visible_probabilities, generator, steps=1, sampler=None):
    """Reuse KPP's energy objective with detached positive/negative states.

    Default CD-k alternates exact Bernoulli conditionals, using an owned RNG.
    A supplied Kaiwu optimizer instead provides negative states via sample().
    Annealer outputs give a sampled energy surrogate, not an exact likelihood.
    Returned sample counts describe the actual negative states used.
    """
    if steps <= 0:
        raise ValueError("CD steps must be positive")
    if visible_probabilities.ndim != 2 or visible_probabilities.shape[0] == 0:
        raise ValueError("RBM observations must be a nonempty node batch")
    with torch.no_grad():
        visible = torch.bernoulli(visible_probabilities.detach(), generator=generator)
        positive = rbm.get_hidden(visible)
        if sampler is None:
            negative_visible = visible
            for _ in range(steps):
                hidden_prob = rbm.get_hidden(negative_visible)[:, rbm.num_visible:]
                hidden = torch.bernoulli(hidden_prob, generator=generator)
                visible_prob = rbm.get_visible(hidden)[:, :rbm.num_visible]
                negative_visible = torch.bernoulli(visible_prob, generator=generator)
            negative = rbm.get_hidden(negative_visible)
        else:
            negative = rbm.sample(sampler)
        if negative.shape[0] == 0 or not torch.isfinite(negative).all():
            raise ValueError("The sampler returned no finite negative states")
    return rbm.objective(positive, negative), negative.shape[0]
