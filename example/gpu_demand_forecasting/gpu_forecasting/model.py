"""KPP-native conditional Restricted Boltzmann Machine.

``ConditionalRBM`` directly inherits KPP's ``RestrictedBoltzmannMachine`` so
that KPP manages parameter registration, device synchronization, the
unconditional Hamiltonian, parameter clipping, Ising conversion, and sampler
decoding. This module adds only condition-dependent bias fields and the
derived conditional probability, free-energy, objective, and exact-marginal
diagnostic methods.

Energy convention (visible ``v``, hidden ``h``, condition ``c``)::

    E(v, h | c) = -A(c)^T v - B(c)^T h - v^T W h
    A(c) = a + U c,    B(c) = b + V c

``W = quadratic_coef`` has shape ``[V, H]`` and KPP's ``linear_bias`` is the
concatenation ``[a, b]``. Condition projections are ``visible_condition_coef``
``U`` with shape ``[V, C]`` and ``hidden_condition_coef`` ``V`` with shape
``[H, C]``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from kaiwu.torch_plugin import RestrictedBoltzmannMachine

from .config import BITS_PER_HORIZON, HORIZONS, STATES_PER_HORIZON, VISIBLE_DIM


class ConditionalRBM(RestrictedBoltzmannMachine):
    """Restricted Boltzmann Machine with continuous condition-dependent biases.

    KPP's RBM only accepts full binary states and has no condition argument.
    The optional ``condition`` keyword in the inherited-style methods below is
    the minimal extension required by this application. When ``condition`` is
    ``None``, the methods delegate to KPP's implementation.
    """

    def __init__(
        self,
        num_visible: int,
        num_hidden: int,
        condition_dim: int,
        *,
        quadratic_coef=None,
        linear_bias=None,
        visible_condition_coef=None,
        hidden_condition_coef=None,
        init_scale: float = 0.01,
        device=None,
    ):
        """Initialize KPP parameters and condition projection parameters.

        Args:
            num_visible (int): Number of visible binary units.
            num_hidden (int): Number of hidden binary units.
            condition_dim (int): Condition vector dimension ``C``.
            quadratic_coef (torch.Tensor, optional): Coupling matrix ``W`` with
                shape ``[num_visible, num_hidden]``.
            linear_bias (torch.Tensor, optional): Concatenated bias
                ``[visible_bias, hidden_bias]`` with shape
                ``[num_visible + num_hidden]``.
            visible_condition_coef (torch.Tensor, optional): Matrix ``U`` with
                shape ``[num_visible, condition_dim]``.
            hidden_condition_coef (torch.Tensor, optional): Matrix ``V`` with
                shape ``[num_hidden, condition_dim]``.
            init_scale (float): Standard deviation for random initialization of
                any omitted parameter.
            device (torch.device, optional): Parameter device; defaults to CUDA
                if available, otherwise CPU.

        Raises:
            ValueError: If dimensions, shapes, or ``init_scale`` are invalid.
        """
        if isinstance(num_visible, bool) or int(num_visible) < 1:
            raise ValueError("num_visible must be a positive integer")
        if isinstance(num_hidden, bool) or int(num_hidden) < 1:
            raise ValueError("num_hidden must be a positive integer")
        if isinstance(condition_dim, bool) or int(condition_dim) < 1:
            raise ValueError("condition_dim must be positive")
        if not math.isfinite(float(init_scale)) or float(init_scale) <= 0.0:
            raise ValueError("init_scale must be finite and positive")
        resolved_device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        if quadratic_coef is None:
            quadratic_coef = (
                torch.randn(
                    (num_visible, num_hidden), device=resolved_device, dtype=torch.float32
                )
                * float(init_scale)
            )
        super().__init__(
            num_visible,
            num_hidden,
            quadratic_coef=quadratic_coef,
            linear_bias=linear_bias,
            device=resolved_device,
        )
        if tuple(self.quadratic_coef.shape) != (num_visible, num_hidden):
            raise ValueError(
                f"quadratic_coef must have shape ({num_visible}, {num_hidden})"
            )
        if tuple(self.linear_bias.shape) != (num_visible + num_hidden,):
            raise ValueError(
                f"linear_bias must have shape ({num_visible + num_hidden},)"
            )
        self.condition_dim = int(condition_dim)
        dtype = self.linear_bias.dtype
        param_device = self.linear_bias.device

        if visible_condition_coef is None:
            visible_condition_coef = (
                torch.randn(
                    num_visible, self.condition_dim, dtype=dtype, device=param_device
                )
                * float(init_scale)
            )
        else:
            visible_condition_coef = torch.as_tensor(
                visible_condition_coef, dtype=dtype, device=param_device
            )
        if hidden_condition_coef is None:
            hidden_condition_coef = (
                torch.randn(
                    num_hidden, self.condition_dim, dtype=dtype, device=param_device
                )
                * float(init_scale)
            )
        else:
            hidden_condition_coef = torch.as_tensor(
                hidden_condition_coef, dtype=dtype, device=param_device
            )
        if tuple(visible_condition_coef.shape) != (num_visible, self.condition_dim):
            raise ValueError(
                "visible_condition_coef must have shape "
                f"({num_visible}, {self.condition_dim})"
            )
        if tuple(hidden_condition_coef.shape) != (num_hidden, self.condition_dim):
            raise ValueError(
                "hidden_condition_coef must have shape "
                f"({num_hidden}, {self.condition_dim})"
            )
        self.visible_condition_coef = torch.nn.Parameter(visible_condition_coef)
        self.hidden_condition_coef = torch.nn.Parameter(hidden_condition_coef)

    def _prepare_condition(self, condition, batch_size=None) -> torch.Tensor:
        """Validate and align a condition input with model dtype/device.

        Args:
            condition (torch.Tensor | array-like): Condition vector ``[C]``,
                single row ``[1,C]``, or batch ``[B,C]``.
            batch_size (int, optional): Required batch size; a single row is
                broadcast when ``batch_size != 1``.

        Returns:
            torch.Tensor: Condition tensor of shape ``[B,C]`` on the parameter
            device and dtype.

        Raises:
            ValueError: If shape, finiteness, or batch alignment is invalid.
        """
        if not torch.is_tensor(condition):
            condition = torch.as_tensor(condition)
        condition = condition.to(
            device=self.linear_bias.device, dtype=self.linear_bias.dtype
        )
        if condition.ndim == 1:
            condition = condition.unsqueeze(0)
        if condition.ndim != 2 or condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"condition must have shape [B,{self.condition_dim}], "
                f"got {tuple(condition.shape)}"
            )
        if not torch.isfinite(condition).all():
            raise ValueError("condition contains non-finite values")
        if batch_size is not None:
            if condition.shape[0] == 1 and batch_size != 1:
                condition = condition.expand(batch_size, -1)
            elif condition.shape[0] != batch_size:
                raise ValueError(
                    "condition and state batch sizes do not match: "
                    f"{condition.shape[0]} vs {batch_size}"
                )
        return condition

    def effective_biases(self, condition) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute condition-dependent fields ``A(c)`` and ``B(c)``.

        Args:
            condition (torch.Tensor | array-like): Condition input broadcast
                according to :meth:`_prepare_condition`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``A(c)`` with shape ``[B,V]``
            and ``B(c)`` with shape ``[B,H]``.
        """
        c = self._prepare_condition(condition)
        visible_bias = self.visible_bias.unsqueeze(0) + c @ self.visible_condition_coef.t()
        hidden_bias = self.hidden_bias.unsqueeze(0) + c @ self.hidden_condition_coef.t()
        return visible_bias, hidden_bias

    def forward(self, s_all: torch.Tensor, condition=None) -> torch.Tensor:
        """Compute conditional energy per sample, delegating base terms to KPP.

        Args:
            s_all (torch.Tensor): Full binary state ``[v,h]`` with shape
                ``[B,V+H]``.
            condition (torch.Tensor | array-like, optional): Condition input;
                when omitted, KPP's unconditional RBM energy is returned.

        Returns:
            torch.Tensor: Energy tensor with shape ``[B]``.
        """
        base_energy = super().forward(s_all)
        if condition is None:
            return base_energy
        c = self._prepare_condition(condition, s_all.shape[0])
        visible = s_all[:, : self.num_visible]
        hidden = s_all[:, self.num_visible :]
        visible_shift = c @ self.visible_condition_coef.t()
        hidden_shift = c @ self.hidden_condition_coef.t()
        return (
            base_energy
            - (visible * visible_shift).sum(dim=-1)
            - (hidden * hidden_shift).sum(dim=-1)
        )

    def hidden_prob(self, s_visible: torch.Tensor, condition) -> torch.Tensor:
        """Compute conditional hidden probability ``p(h_j=1 | v, c)``.

        Args:
            s_visible (torch.Tensor): Visible bits with shape ``[B,V]``.
            condition (torch.Tensor | array-like): Condition input aligned to
                the visible batch.

        Returns:
            torch.Tensor: Hidden probabilities with shape ``[B,H]``.
        """
        c = self._prepare_condition(condition, s_visible.shape[0])
        _, hidden_bias = self.effective_biases(c)
        return torch.sigmoid(s_visible @ self.quadratic_coef + hidden_bias)

    def visible_prob(self, s_hidden: torch.Tensor, condition) -> torch.Tensor:
        """Compute conditional visible probability ``p(v_i=1 | h, c)``.

        Args:
            s_hidden (torch.Tensor): Hidden bits with shape ``[B,H]``.
            condition (torch.Tensor | array-like): Condition input aligned to
                the hidden batch.

        Returns:
            torch.Tensor: Visible probabilities with shape ``[B,V]``.
        """
        c = self._prepare_condition(condition, s_hidden.shape[0])
        visible_bias, _ = self.effective_biases(c)
        return torch.sigmoid(s_hidden @ self.quadratic_coef.t() + visible_bias)

    def get_hidden(
        self,
        s_visible: torch.Tensor,
        requires_grad: bool = False,
        bernoulli: bool = False,
        condition=None,
    ) -> torch.Tensor:
        """Propagate visible states to hidden probabilities or Bernoulli samples.

        Args:
            s_visible (torch.Tensor): Visible bits with shape ``[B,V]``.
            requires_grad (bool): Whether gradients are enabled for the
                conditional branch; KPP's unconditional method receives the
                same flag.
            bernoulli (bool): If True draw Bernoulli hidden samples; otherwise
                return the conditional hidden expectation.
            condition (torch.Tensor | array-like, optional): Condition input;
                when omitted, delegate directly to KPP RBM.

        Returns:
            torch.Tensor: Full-state tensor ``[v,h]`` with shape ``[B,V+H]``.
        """
        if condition is None:
            return super().get_hidden(
                s_visible, requires_grad=requires_grad, bernoulli=bernoulli
            )
        context = torch.enable_grad if requires_grad else torch.no_grad
        with context():
            s_all = torch.zeros(
                s_visible.size(0),
                self.num_nodes,
                device=self.device,
                dtype=self.linear_bias.dtype,
            )
            s_all[:, : self.num_visible] = s_visible
            probability = self.hidden_prob(s_visible, condition)
            if bernoulli:
                s_all[:, self.num_visible :] = (
                    probability > torch.rand_like(probability)
                ).to(probability.dtype)
            else:
                s_all[:, self.num_visible :] = probability
            return s_all

    def get_visible(
        self,
        s_hidden: torch.Tensor,
        bernoulli: bool = False,
        condition=None,
    ) -> torch.Tensor:
        """Propagate hidden states to visible probabilities or Bernoulli samples.

        Args:
            s_hidden (torch.Tensor): Hidden bits with shape ``[B,H]``.
            bernoulli (bool): If True draw Bernoulli visible samples; otherwise
                return conditional visible expectations.
            condition (torch.Tensor | array-like, optional): Condition input;
                when omitted, delegate directly to KPP RBM.

        Returns:
            torch.Tensor: Full-state tensor ``[v,h]`` with shape ``[B,V+H]``.
        """
        if condition is None:
            return super().get_visible(s_hidden, bernoulli=bernoulli)
        with torch.no_grad():
            s_all = torch.zeros(
                s_hidden.size(0),
                self.num_nodes,
                device=self.device,
                dtype=self.linear_bias.dtype,
            )
            s_all[:, self.num_visible :] = s_hidden
            probability = self.visible_prob(s_hidden, condition)
            if bernoulli:
                s_all[:, : self.num_visible] = (
                    probability > torch.rand_like(probability)
                ).to(probability.dtype)
            else:
                s_all[:, : self.num_visible] = probability
            return s_all

    def free_energy(self, s_visible: torch.Tensor, condition) -> torch.Tensor:
        """Compute conditional free energy ``-log sum_h exp(-E(v,h|c))``.

        Args:
            s_visible (torch.Tensor): Visible bits with shape ``[B,V]``.
            condition (torch.Tensor | array-like): Condition input aligned to
                the visible batch.

        Returns:
            torch.Tensor: Free energy per sample with shape ``[B]``.
        """
        c = self._prepare_condition(condition, s_visible.shape[0])
        visible_bias, hidden_bias = self.effective_biases(c)
        with torch.no_grad():
            visible_term = -(s_visible * visible_bias).sum(dim=-1)
            hidden_term = F.softplus(
                hidden_bias + s_visible @ self.quadratic_coef
            ).sum(dim=-1)
        return visible_term - hidden_term

    def objective(
        self,
        s_positive: torch.Tensor,
        s_negative: torch.Tensor,
        positive_condition=None,
        negative_condition=None,
    ) -> torch.Tensor:
        """Return mean positive energy minus mean negative energy.

        For conditional training, both condition arguments must be supplied.
        The states may contain conditional hidden expectations (Visible-RB)
        rather than binary hidden samples; because energy is linear in visible
        and hidden units, the expectation is represented directly. Callers
        detach those expectations so autograd differentiates only model
        parameters.

        Args:
            s_positive (torch.Tensor): Positive-phase full states ``[Bp,V+H]``.
            s_negative (torch.Tensor): Negative-phase full states
                ``[Bn,V+H]``.
            positive_condition (torch.Tensor | array-like, optional):
                Conditions for positive states.
            negative_condition (torch.Tensor | array-like, optional):
                Conditions for negative states; must be provided together with
                ``positive_condition``.

        Returns:
            torch.Tensor: Scalar energy difference.

        Raises:
            ValueError: If exactly one condition argument is supplied.
        """
        if positive_condition is None and negative_condition is None:
            return super().objective(s_positive, s_negative)
        if positive_condition is None or negative_condition is None:
            raise ValueError(
                "provide both positive_condition and negative_condition, or neither"
            )
        return self(s_positive, condition=positive_condition).mean() - self(
            s_negative, condition=negative_condition
        ).mean()

    def conditioned_rbm(self, condition) -> RestrictedBoltzmannMachine:
        """Fold one condition into a detached KPP RBM for Ising/sampler reuse.

        KPP's ``sample(sampler)`` expects a model without external condition
        inputs. Freezing ``A(c)`` and ``B(c)`` into a KPP RBM's
        ``linear_bias`` lets KPP perform Ising matrix construction, solver
        invocation, and auxiliary-spin decoding through
        ``folded.sample(sampler)``.

        Args:
            condition (torch.Tensor | array-like): A single condition vector
                with shape ``[C]`` or ``[1,C]``.

        Returns:
            RestrictedBoltzmannMachine: Detached KPP RBM with folded effective
            biases and copied coupling matrix.

        Raises:
            ValueError: If the condition does not have exactly one row.
        """
        c = self._prepare_condition(condition)
        if c.shape[0] != 1:
            raise ValueError("conditioned_rbm expects exactly one condition row")
        visible_bias, hidden_bias = self.effective_biases(c)
        folded = RestrictedBoltzmannMachine(
            self.num_visible,
            self.num_hidden,
            quadratic_coef=self.quadratic_coef.detach().clone(),
            linear_bias=torch.cat(
                [visible_bias[0], hidden_bias[0]]
            ).detach().clone(),
            device=self.device,
        )
        return folded.requires_grad_(False)

    def exact_marginal_gray(self, condition) -> torch.Tensor:
        """Enumerate all ``2**H`` hidden states for exact per-horizon Gray PMFs.

        Args:
            condition (torch.Tensor | array-like): Condition rows with shape
                ``[B,C]`` or ``[1,C]``.

        Returns:
            torch.Tensor: Exact marginal probabilities with shape
            ``[B,4,128]`` over Gray-integer states H1..H4.

        Raises:
            ValueError: If the model visible width is not the configured 4x7
                layout.
        """
        c = self._prepare_condition(condition)
        batch = c.shape[0]
        visible_bias, hidden_bias = self.effective_biases(c)
        n_hidden_states = 1 << self.num_hidden
        shifts = torch.arange(self.num_hidden, device=c.device)
        codes = torch.arange(n_hidden_states, device=c.device)[:, None]
        hidden_table = ((codes >> shifts) & 1).to(self.linear_bias.dtype)
        visible_logits = visible_bias[:, :, None] + (
            (hidden_table @ self.quadratic_coef.t()).t().unsqueeze(0)
        )
        log_weights = hidden_bias @ hidden_table.t() + F.softplus(
            visible_logits
        ).sum(dim=1)
        if self.num_visible != VISIBLE_DIM:
            raise ValueError(
                "exact_marginal_gray expects the configured 4x7 visible layout"
            )
        words = torch.arange(STATES_PER_HORIZON, device=c.device)[:, None]
        bit_shifts = torch.arange(BITS_PER_HORIZON, device=c.device)[None, :]
        word_bits = ((words >> bit_shifts) & 1).to(self.linear_bias.dtype)
        marginals = []
        for horizon in range(HORIZONS):
            logits = visible_logits[
                :, horizon * BITS_PER_HORIZON : (horizon + 1) * BITS_PER_HORIZON, :
            ]
            log_one = -F.softplus(-logits)
            log_zero = -F.softplus(logits)
            log_weights_word = (
                torch.einsum("gj,bjs->bgs", word_bits, log_one)
                + torch.einsum("gj,bjs->bgs", 1.0 - word_bits, log_zero)
                + log_weights[:, None, :]
            )
            marginals.append(
                torch.softmax(torch.logsumexp(log_weights_word, dim=2), dim=1)
            )
        result = torch.stack(marginals, dim=1)
        if result.shape != (batch, HORIZONS, STATES_PER_HORIZON):
            raise RuntimeError("unexpected exact marginal shape")
        return result
