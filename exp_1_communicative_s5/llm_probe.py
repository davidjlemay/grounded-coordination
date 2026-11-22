"""
LLM inference with hidden-state capture.

Extends the How_Many_Minds run_inference.py approach to also capture transformer
hidden states at each turn, enabling the grounding estimator to run on real LLM
activations rather than synthetic data.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .dialogue_generator import MultiTurnDialogue

# Reuse HMM utilities for True/False token detection
_HMM_PATH = Path(__file__).resolve().parent.parent.parent / "How_Many_Minds_Can_LLMs_Track"


def _load_hmm_utils():
    """Lazy import from How_Many_Minds to avoid hard dependency at module load."""
    sys.path.insert(0, str(_HMM_PATH / "scripts"))
    from run_inference import detect_true_false_ids, build_prompt  # noqa: PLC0415
    return detect_true_false_ids, build_prompt


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _build_context_prefix(
    dialogue: MultiTurnDialogue,
    role: str,
    up_to_turn: int,
) -> str:
    """Build the context string an agent sees at turn t.

    Includes: background + role-specific perspective + all previous turns as dialogue.
    """
    perspective = dialogue.perspective_A if role == "A" else dialogue.perspective_B
    other_agent = dialogue.agent_names[1] if role == "A" else dialogue.agent_names[0]

    lines = [dialogue.background, "", perspective, ""]
    if up_to_turn > 0:
        lines.append("Conversation so far:")
        for t in range(up_to_turn):
            turn = dialogue.turns[t]
            lines.append(f"{turn.speaker}: {turn.message}")
        lines.append("")

    return "\n".join(lines)


def _build_probe_prompt_parts(
    dialogue: MultiTurnDialogue,
    role: str,
    up_to_turn: int,
) -> tuple:
    """context, query built separately so callers can locate the context/query token
    boundary for position-resolved hidden-state capture (see LLMProbe.probe_turn's
    'context_end' position)."""
    context = _build_context_prefix(dialogue, role, up_to_turn)
    other_agent = dialogue.agent_names[1] if role == "A" else dialogue.agent_names[0]
    query = dialogue.query.replace("{other}", other_agent)
    return context, query


def _build_probe_prompt(
    dialogue: MultiTurnDialogue,
    role: str,
    up_to_turn: int,
) -> str:
    """Build full prompt including the probing question for the current turn."""
    context, query = _build_probe_prompt_parts(dialogue, role, up_to_turn)
    return context + query


# ---------------------------------------------------------------------------
# LLMProbe
# ---------------------------------------------------------------------------

class LLMProbe:
    """Runs LLM inference with hidden-state capture on dialogue turns.

    Loads a HuggingFace causal language model with output_hidden_states=True.
    Extracts last-token hidden states from specified layers at each forward pass.
    """

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        dtype: str = "bf16",
        load_in_4bit: bool = False,
        apply_chat_template: bool = False,
        enable_thinking: Optional[bool] = None,
    ):
        """dtype: 'bf16' (default), 'fp16', or 'fp32'.

        Some torch/CUDA combinations (older than torch 2.1) lack a CUDA kernel for
        torch.triu on BFloat16, which Gemma2's causal-mask construction calls unconditionally
        -- this surfaces as "triu_tril_cuda_template not implemented for 'BFloat16'" on model
        forward. If that happens, pass dtype='fp32' as the safe fallback; avoid 'fp16' for
        Gemma2 specifically, since its attention-logit softcapping can overflow fp16's range
        (the model card recommends bf16 or fp32).

        apply_chat_template: False (default) preserves every existing model's behavior exactly
            -- the raw context+query string, no template. Set True to run the prompt through
            `tokenizer.apply_chat_template` instead, needed for reasoning-capable models where
            the chat template (Qwen3) or a reasoning system prompt (Magistral, via
            MistralCommonBackend -- see `_uses_mistral_common`) is the only way to reach
            `enable_thinking`. Opt-in and isolated: nothing changes for any model that doesn't
            pass this.
        enable_thinking: True/False selects thinking vs. non-thinking rendering when not None
            (ignored otherwise, and ignored entirely if apply_chat_template=False) -- the
            mechanism differs per backend (see `_chat_template_kwargs`/
            `_chat_template_messages`), because there is no shared one across model families.
            This project always forces the True/False choice from the position where generation
            would start -- i.e. before any reasoning content could be generated -- via the same
            single forward pass + _get_tf_logits used for every non-reasoning model, not by
            actually letting the model reason via .generate(). enable_thinking still changes what
            gets measured even without generation, because it changes what gets rendered before
            that position: for Qwen3, True leaves nothing before the answer position (the model
            is caught at the exact point it could open a `<think>` block) while False injects a
            pre-closed empty `<think></think>` first, matching Qwen2.5-Instruct's behavior; for
            Magistral, True prepends the model's own recommended reasoning system prompt (its
            `reasoning_effort` request field exists in mistral_common but is verified NOT
            supported by this checkpoint's tokenizer -- see `_chat_template_kwargs`), False omits
            it. Magistral has no dedicated `<think>`/`</think>` special tokens for this checkpoint
            either (verified: both tokenize as ordinary multi-token word pieces) -- it's trained,
            via RL, to produce them as literal text when given that system prompt, not something
            a request field or template variable controls.
        """

        self.model_id = model_id
        self.apply_chat_template = apply_chat_template
        self.enable_thinking = enable_thinking

        kwargs: Dict = dict(device_map=device if device != "cpu" else None)
        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]

        if load_in_4bit:
            from transformers import BitsAndBytesConfig  # noqa: PLC0415
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype
            )
        else:
            kwargs["torch_dtype"] = torch_dtype

        # Mistral recommends mistral-common as the tokenization ground truth for their models
        # rather than generic HF chat templates (docs.mistral.ai's tokenization cookbook);
        # MistralCommonBackend (transformers' PreTrainedTokenizerBase-compatible wrapper around
        # it) is a drop-in for everywhere else in this file that calls the standard tokenizer
        # interface (encode/__call__/apply_chat_template), so no other code needs to branch on
        # this. Model class is a separate question: Ministral-3 resolves to a vision-language
        # composite (Mistral3ForConditionalGeneration, config.json declares it, has a nested
        # text_config) despite loading through what looks like a plain causal LM path, but
        # Magistral-Small-2506 is a plain dense MistralForCausalLM (verified via AutoConfig:
        # architectures=['MistralForCausalLM'], num_hidden_layers at the config root, no
        # text_config) -- only Ministral needs the composite model class.
        self._uses_mistral_common = "Ministral" in self.model_id or "Magistral" in self.model_id
        if self._uses_mistral_common:
            from transformers import MistralCommonBackend  # noqa: PLC0415
            tokenizer = MistralCommonBackend.from_pretrained(self.model_id)
        else:
            from transformers import AutoTokenizer  # noqa: PLC0415
            tokenizer = AutoTokenizer.from_pretrained(model_id)

        if "Ministral" in self.model_id:
            from transformers import Mistral3ForConditionalGeneration  # noqa: PLC0415
            self.model = Mistral3ForConditionalGeneration.from_pretrained(
                self.model_id, output_hidden_states=True, **kwargs
            )
        else:
            from transformers import AutoModelForCausalLM  # noqa: PLC0415
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, output_hidden_states=True, **kwargs
            )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer

        self.model.eval()

        self.n_layers = getattr(
            self.model.config,
            "num_hidden_layers",
            getattr(getattr(self.model.config, "text_config", None), "num_hidden_layers", None)
        )

        if self.n_layers is None:
            raise AttributeError("Could not locate 'num_hidden_layers' at the root or within 'text_config'.")

        try:
            self._detect_tf_ids, self._build_prompt_fn = _load_hmm_utils()
        except Exception:
            self._detect_tf_ids = None
            self._build_prompt_fn = None

        # Computed once here, not per-turn: the template's fixed prefix (system prompt, role
        # open tag, any leading BOS) doesn't depend on the dialogue content, only on
        # enable_thinking, which is fixed for the life of this LLMProbe.
        self._chat_template_prefix_len = (
            self._find_chat_template_prefix_len() if self.apply_chat_template else None
        )

    def _chat_template_kwargs(self) -> Dict:
        """Qwen3's Jinja template reads a plain `enable_thinking` bool kwarg to
        apply_chat_template. mistral-common models get nothing here -- see
        _chat_template_messages for how enable_thinking reaches Magistral instead.

        mistral_common.protocol.instruct.request.ChatCompletionRequest also exposes a
        `reasoning_effort` enum (`.none`/`.high`) that looked like the equivalent mechanism, and
        MistralCommonBackend.apply_chat_template accepts it -- but verified directly against
        Magistral-Small-2506's own tokenizer (not assumed from the API's existence) that it
        raises `InvalidRequestException: reasoning_effort='high' is not supported for this
        model`. mistral_common's own "V15+" comment on this feature explains why: this
        checkpoint's tokenizer predates it. Not used.
        """
        if self.enable_thinking is None or self._uses_mistral_common:
            return {}
        return {"enable_thinking": self.enable_thinking}

    # Magistral's own recommended system prompt for enabling its <think>...</think> reasoning
    # mode (verbatim from the model card, https://huggingface.co/mistralai/Magistral-Small-2506
    # -- fetched via an automated summarizer, not hand-copied off the page, so spot-check it
    # against the live README before a real run). Unlike Qwen3's enable_thinking or the
    # reasoning_effort attempt above, Magistral-Small-2506 has no request-level or template-level
    # reasoning switch at all: <think>/</think> aren't even dedicated special tokens for this
    # checkpoint (verified: both tokenize as ordinary multi-token word pieces, same as [THINK]/
    # [/THINK] -- confirming this is literal text the model was trained via RL to produce when
    # given this exact instruction, not something the tokenizer or a request field controls).
    # Reasoning is turned on by including this system message; turned off by omitting it.
    _MAGISTRAL_THINKING_SYSTEM_PROMPT = (
        "A user will ask you to solve a task. You should first draft your thinking process "
        "(inner monologue) until you have derived the final answer. Afterwards, write a "
        "self-contained summary of your thoughts (i.e. your summary should be succinct but "
        "contain all the critical steps you needed to reach the conclusion). You should use "
        "Markdown to format your response. Write both your thoughts and summary in the same "
        "language as the task posed by the user. NEVER use \\boxed{} in your response."
    )

    def _chat_template_messages(self, content: str) -> List[Dict]:
        messages = []
        if self.enable_thinking and "Magistral" in self.model_id:
            messages.append({"role": "system", "content": self._MAGISTRAL_THINKING_SYSTEM_PROMPT})
        messages.append({"role": "user", "content": content})
        return messages

    def _render_chat_template(self, content: str, add_generation_prompt: bool) -> str:
        return self.tokenizer.apply_chat_template(
            self._chat_template_messages(content),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **self._chat_template_kwargs(),
        )

    def _find_chat_template_prefix_len(self) -> int:
        """Token count of everything the template renders BEFORE the user message content --
        system prompt, role-open tag, any leading BOS -- found by rendering two single-character
        placeholder contents and diffing their tokenized common prefix, rather than parsing the
        template's Jinja source. The prefix doesn't depend on the content (that's what makes it a
        prefix), so the two renders are identical up to where content starts and diverge at the
        placeholder character; render with add_generation_prompt=False since that flag only
        changes what's appended AFTER the content, not the prefix before it. Same
        shared-tokenized-prefix assumption probe_turn's own context_end calculation already
        relies on for the untemplated case.
        """
        a = self.tokenizer(self._render_chat_template("A", add_generation_prompt=False))["input_ids"]
        b = self.tokenizer(self._render_chat_template("B", add_generation_prompt=False))["input_ids"]
        i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]:
            i += 1
        return i

    def _resolve_layers(self, return_layers: List[int]) -> List[int]:
        """Convert negative layer indices to absolute indices."""
        return [l % (self.n_layers + 1) for l in return_layers]

    @torch.no_grad()
    def probe_turn(
        self,
        prompt: str,
        return_layers: Optional[List[int]] = None,
        context: Optional[str] = None,
        positions: List[str] = ("answer",),
    ) -> Dict:
        """Run one forward pass and return logits + hidden states at the requested positions.

        return_layers: which transformer layers to return (negative indexing ok).
            None defaults to [-1] (last layer only).
        context: the prefix of `prompt` up to (not including) the True/False query -- required
            iff "context_end" is in `positions`. Used only to locate a token boundary; not
            re-encoded through the model (no extra forward pass).
        If self.apply_chat_template, `prompt` is rendered through the chat template
            (tokenizer.apply_chat_template, with enable_thinking if set) before tokenizing, with
            add_generation_prompt=True so the sequence ends exactly where the model would start
            generating -- including, for a thinking-capable model with enable_thinking=True,
            before any `<think>` content, since no generation ever actually happens here (see
            LLMProbe.__init__). "answer" then reads that position exactly as for every other
            model. "context_end" is relocated using self._chat_template_prefix_len (the token
            count of the template's fixed prefix, computed once at load time) plus the token
            count of `context` alone tokenized WITHOUT special tokens (add_special_tokens=False:
            unlike the untemplated case below, this length gets SUMMED onto the prefix length
            rather than used as a direct position index, so a spuriously-added second BOS would
            double-count).
        positions: which token positions to read hidden states from, any of:
            "answer" -- the last real token of the full prompt, i.e. where the model is about
                to emit its True/False answer (the only position captured before this session's
                investigation into why that read-out is content-insensitive on some models).
            "context_end" -- the last real token of `context` alone, i.e. right after the agent
                has read the dialogue but before the yes/no query is appended. Lets a downstream
                probe check whether the model's internal state already encodes the disambiguating
                content even when the final answer-token logit doesn't reflect it.
            Both positions come from the SAME forward pass (out.hidden_states already contains
            every position; this just reads two slices of it instead of one), so requesting both
            costs no extra model compute.
        Returns:
            logits: np.ndarray [vocab_size], at the "answer" position (independent of `positions`)
            hidden_states: {position_name: {layer_idx: np.ndarray [d_model]}}
            true_logit, false_logit: float
            prediction: 'True' | 'False'
        """
        if return_layers is None:
            return_layers = [-1]

        full_text = (
            self._render_chat_template(prompt, add_generation_prompt=True)
            if self.apply_chat_template else prompt
        )

        enc = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding=False,
        )
        input_ids = enc["input_ids"].to(self.model.device)
        attn_mask = enc["attention_mask"].to(self.model.device)

        # output_hidden_states=True explicitly here, not just at from_pretrained (which sets
        # self.model.config.output_hidden_states but that's not enough for every architecture):
        # composite/vision-language models (e.g. Mistral3ForConditionalGeneration, resolved for
        # mistralai/Ministral-3-8B-Instruct-2512 despite loading through AutoModelForCausalLM --
        # its Mistral3Config nests a separate text_config for the language backbone) route
        # output_hidden_states through their own forward() parameter into the internal LM call,
        # and don't reliably read it back off the top-level config the way a plain *ForCausalLM
        # does. Without this, out.hidden_states silently comes back None on those models even
        # though the config flag is set and the forward pass itself succeeds -- confirmed on
        # Ministral-3-8B (TypeError: 'NoneType' object is not subscriptable at the hidden_states
        # indexing below). Passing it here is a no-op for plain causal LMs where the config
        # default already covers it.
        out = self.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        # hidden_states: tuple of (n_layers+1) tensors, each [1, seq_len, d_model]
        n_real = attn_mask[0].sum().item()
        answer_pos = n_real - 1  # last real token position

        pos_idx: Dict[str, int] = {}
        if "answer" in positions:
            pos_idx["answer"] = answer_pos
        if "context_end" in positions:
            if context is None:
                raise ValueError("positions includes 'context_end' but no context was given")
            if self.apply_chat_template:
                # self._chat_template_prefix_len (tokens before the content starts, including
                # any leading BOS -- computed once at load time) PLUS context's own token count
                # tokenized WITHOUT special tokens, since context sits embedded mid-sequence
                # here, not at its own sequence start -- add_special_tokens=True would insert a
                # second BOS that has no counterpart in the real full sequence and would throw
                # the position off. See LLMProbe.__init__/_find_chat_template_prefix_len.
                context_len = (
                    self._chat_template_prefix_len
                    + len(self.tokenizer(context, add_special_tokens=False)["input_ids"])
                )
            else:
                # Tokenized the SAME way (same add_special_tokens default) as `prompt` itself, so
                # its length is directly the index where the query begins within the full
                # sequence -- BPE/SentencePiece tokenize a shared prefix consistently, so this
                # recovers the boundary without a second forward pass.
                context_len = len(self.tokenizer(context)["input_ids"])
            # Clamped in case `prompt` was truncated at max_length=2048 while `context` alone
            # wasn't (context_end would otherwise point past the end of the truncated sequence).
            pos_idx["context_end"] = min(context_len - 1, n_real - 1)

        abs_layers = self._resolve_layers(return_layers)
        hidden = {
            pos_name: {
                layer_idx: out.hidden_states[layer_idx][0, idx, :].float().cpu().numpy()
                for layer_idx in abs_layers
            }
            for pos_name, idx in pos_idx.items()
        }

        logits_last = out.logits[0, answer_pos, :].float().cpu().numpy()

        # True/False logit extraction (always at the answer position -- this is the model's
        # actual emitted decision, independent of which positions were requested for probing)
        true_logit, false_logit, p_true = self._get_tf_logits(logits_last)
        prediction = "True" if true_logit >= false_logit else "False"

        return dict(
            logits=logits_last,
            hidden_states=hidden,
            true_logit=float(true_logit),
            false_logit=float(false_logit),
            p_true=p_true,
            prediction=prediction,
        )

    @torch.no_grad()
    def probe_turn_batch(
        self,
        prompts: List[str],
        contexts: Optional[List[Optional[str]]] = None,
        return_layers: Optional[List[int]] = None,
        positions: List[str] = ("answer",),
    ) -> List[Dict]:
        """Batched probe_turn: runs len(prompts) prompts through ONE forward pass and returns
        one result dict per prompt, in exactly the shape probe_turn returns for a single item.

        Numerically identical to calling probe_turn once per prompt, not just an approximation:
        padding is forced to the right (regardless of the tokenizer's own default padding_side),
        so every padding token sits at a position strictly after that row's real content. Causal
        attention means a real token at position i can only attend to positions <= i, so it can
        never attend to a padding token (which only ever appears at positions >= that row's
        n_real) -- padding a shorter sequence to match a longer batch-mate changes nothing about
        any real token's hidden state, it only adds compute on padding positions themselves,
        which this method's per-row indexing (idx < n_real_b always) never reads. This is the
        standard justification for right-padding a non-autoregressive forward pass; it would NOT
        hold for left-padding (real content would shift position per-row) or for actually
        calling .generate() on padded input (KV-cache position ids need the left-padded
        convention instead) -- neither applies here, since this only ever does one forward pass
        and never generates.

        contexts: parallel to prompts; entries may be None unless "context_end" is in
            `positions` for that item (same requirement as probe_turn's own `context` arg).
        """
        if return_layers is None:
            return_layers = [-1]
        if contexts is None:
            contexts = [None] * len(prompts)
        if len(contexts) != len(prompts):
            raise ValueError(f"contexts has {len(contexts)} entries, prompts has {len(prompts)}")

        texts = [
            self._render_chat_template(p, add_generation_prompt=True) if self.apply_chat_template else p
            for p in prompts
        ]

        # Force right-padding for this call regardless of the tokenizer's own default (some
        # checkpoints' tokenizer_config.json ships padding_side="left", tuned for .generate());
        # restored afterward so probe_turn and any other caller keep seeing the tokenizer's
        # original setting.
        prev_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        try:
            enc = self.tokenizer(
                texts, return_tensors="pt", truncation=True, max_length=2048, padding=True,
            )
        finally:
            self.tokenizer.padding_side = prev_padding_side

        input_ids = enc["input_ids"].to(self.model.device)
        attn_mask = enc["attention_mask"].to(self.model.device)

        out = self.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        n_real = attn_mask.sum(dim=1)  # [batch], per-row real (non-pad) token count
        abs_layers = self._resolve_layers(return_layers)

        results: List[Dict] = []
        for b in range(len(prompts)):
            n_real_b = int(n_real[b].item())
            answer_pos = n_real_b - 1

            pos_idx: Dict[str, int] = {}
            if "answer" in positions:
                pos_idx["answer"] = answer_pos
            if "context_end" in positions:
                context = contexts[b]
                if context is None:
                    raise ValueError(
                        f"positions includes 'context_end' but contexts[{b}] is None"
                    )
                if self.apply_chat_template:
                    context_len = (
                        self._chat_template_prefix_len
                        + len(self.tokenizer(context, add_special_tokens=False)["input_ids"])
                    )
                else:
                    context_len = len(self.tokenizer(context)["input_ids"])
                pos_idx["context_end"] = min(context_len - 1, n_real_b - 1)

            hidden = {
                pos_name: {
                    layer_idx: out.hidden_states[layer_idx][b, idx, :].float().cpu().numpy()
                    for layer_idx in abs_layers
                }
                for pos_name, idx in pos_idx.items()
            }

            logits_last = out.logits[b, answer_pos, :].float().cpu().numpy()
            true_logit, false_logit, p_true = self._get_tf_logits(logits_last)
            prediction = "True" if true_logit >= false_logit else "False"

            results.append(dict(
                logits=logits_last,
                hidden_states=hidden,
                true_logit=float(true_logit),
                false_logit=float(false_logit),
                p_true=p_true,
                prediction=prediction,
            ))
        return results

    def _get_tf_logits(self, logits: np.ndarray):
        """Extract True/False logits, and a forced-choice P(True), by trying multiple token
        spellings.

        Resolves each spelling via tok.encode(...)[0], not tok.convert_tokens_to_ids(...).
        convert_tokens_to_ids does a raw vocab lookup on the literal string, so it only finds
        a token that happens to be stored under that exact spelling -- it does NOT apply the
        tokenizer's own normalization, so it silently misses the actual leading-space token
        whenever the vocab stores a space marker instead of a literal space character (e.g.
        byte-level BPE's "Ġtrue" for Qwen/Llama3/GPT2, or SentencePiece's "▁true" for Gemma/
        Llama2). For byte-level-BPE tokenizers this is worse than a silent miss: they have no
        real UNK token (tok.unk_token_id is None), so `convert_tokens_to_ids(" True") !=
        unk_token_id` becomes `None != None` -> False, and the space-prefixed spelling is
        dropped from the candidate set entirely rather than falling back to anything -- leaving
        only bare-word tokens like "True"/"False" that rarely carry the actual next-token
        signal after a prompt ending in "...Answer:". Confirmed on Qwen2.5's tokenizer: this
        silently extracted logits for token ids 2514/4049 ("True"/"False", bare) instead of the
        correct 3007/3557 ("ĠTrue"/"ĠFalse"), producing a near-constant False prediction
        regardless of context. encode() goes through the tokenizer's real pretokenization, so
        it resolves each spelling to the correct id regardless of the underlying vocab
        convention.

        Returns:
            true_logit, false_logit: max raw logit across each side's candidate spellings --
                unchanged from before, still what `prediction` and every existing downstream
                consumer (event detection, the tie-rate/logit-gap diagnostics in
                notes/qwen2.5_32b_second_cluster_replication.md) is graded against.
            p_true: P(True | forced binary choice) -- log-sum-exp the logits of ALL candidate
                spellings on each side (so " True"/"True"/" true"/"true" vote together as one
                answer instead of only the single highest-logit spelling counting, as
                true_logit/false_logit do), then a renormalized 2-way softmax between the two
                sides so p_true + p_false = 1 exactly. This is P(True) *conditional on answering
                True or False* -- it does not reflect how much of the model's total probability
                mass actually falls outside {True, False} (see smoke_test_model.py's
                unconstrained-argmax check for that separate question; a model whose true
                top-1 token is "\\n\\n" can still get a confident-looking p_true here). Added
                alongside true_logit/false_logit/prediction, not replacing them, so every
                existing consumer of those fields is unaffected -- p_true and prediction can
                disagree in rare edge cases by construction (max-of-one-spelling vs.
                sum-across-all-spellings).
        """
        tok = self.tokenizer
        true_spellings = [" True", "True", " true", "true"]
        false_spellings = [" False", "False", " false", "false"]

        def _first_token_ids(spellings: List[str]) -> List[int]:
            ids, seen = [], set()
            for s in spellings:
                enc = tok.encode(s, add_special_tokens=False)
                if enc and enc[0] not in seen:
                    ids.append(enc[0])
                    seen.add(enc[0])
            return ids

        true_ids = _first_token_ids(true_spellings)
        false_ids = _first_token_ids(false_spellings)

        true_logit = max(float(logits[i]) for i in true_ids)
        false_logit = max(float(logits[i]) for i in false_ids)

        def _logsumexp(vals: List[float]) -> float:
            m = max(vals)
            return m + float(np.log(sum(np.exp(v - m) for v in vals)))

        true_mass = _logsumexp([float(logits[i]) for i in true_ids])
        false_mass = _logsumexp([float(logits[i]) for i in false_ids])
        m = max(true_mass, false_mass)
        p_true = float(np.exp(true_mass - m) / (np.exp(true_mass - m) + np.exp(false_mass - m)))

        return true_logit, false_logit, p_true

    def probe_dialogue(
        self,
        dialogue: MultiTurnDialogue,
        role: str,
        return_layers: Optional[List[int]] = None,
        positions: List[str] = ("answer",),
    ) -> Dict:
        """Run probing at each turn of the dialogue for the given agent role.

        At turn t, the agent sees: background + own perspective + turns[0..t-1]
        and is asked: "Does {other_agent} know {fact}?"

        positions: see LLMProbe.probe_turn.

        Every turn's prompt is built purely from the scripted dialogue (_build_probe_prompt_parts
        depends only on `dialogue` and `t`, never on a previous turn's model output), so all
        n_turns prompts for this (dialogue, role) are independent and known upfront -- unlike
        autoregressive generation, there is no turn-to-turn data dependency forcing them to run
        one at a time. They are therefore batched into a single forward pass via
        probe_turn_batch rather than looped through probe_turn, which is a pure speed change:
        probe_turn_batch is numerically identical to calling probe_turn once per item (see its
        docstring), so this returns exactly what the old per-turn loop returned, just faster.

        Returns:
            hidden_states: List[Dict[str, Dict[int, np.ndarray]]] — one per turn (0..n_turns-1),
                each {position_name: {layer_idx: [d_model]}}
            predictions: List[str] — 'True'|'False' per turn
            true_logits: List[float]
            false_logits: List[float]
            p_true: List[float] — P(True | forced binary choice) per turn; see
                LLMProbe._get_tf_logits.
        """
        if return_layers is None:
            return_layers = [-1]

        contexts, queries = [], []
        for t in range(dialogue.n_turns):
            context, query = _build_probe_prompt_parts(dialogue, role, up_to_turn=t)
            contexts.append(context)
            queries.append(query)
        prompts = [c + q for c, q in zip(contexts, queries)]

        batch_results = self.probe_turn_batch(
            prompts, contexts=contexts, return_layers=return_layers, positions=positions,
        )

        all_hidden = [r["hidden_states"] for r in batch_results]
        predictions = [r["prediction"] for r in batch_results]
        true_logits = [r["true_logit"] for r in batch_results]
        false_logits = [r["false_logit"] for r in batch_results]
        p_true = [r["p_true"] for r in batch_results]

        return dict(
            hidden_states=all_hidden,       # List[{position_name: {layer_idx: [d_model]}}]
            predictions=predictions,         # List['True'|'False']
            true_logits=true_logits,
            false_logits=false_logits,
            p_true=p_true,
        )
