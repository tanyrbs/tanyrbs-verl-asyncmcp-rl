# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import inspect
import os
import time
import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, compute_value_loss, get_policy_loss_fn, kl_penalty
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding
from verl.utils.tensor.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
    t0 = time.perf_counter()
    raw_data = data
    raw_model_output = model_output
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)
    sc_outputs = {
        key: no_padding_2_padding(model_output[key], data)
        for key in (
            "sc_correction",
            "sc_sampler_head_mass",
            "sc_train_head_mass",
            "sc_support_aligned",
            "sc_sampler_tail_mass",
            "sc_support_unknown",
        )
        if key in model_output
    }
    sc_extras: dict[str, torch.Tensor] = {}
    for src_key, dst_key in (
        ("sc_d_kl_rev_in", "sc_d_kl_rev_in"),
        ("sc_d_kl_fwd_in", "sc_d_kl_fwd_in"),
        ("sc_log_support_mass_raw", "sc_log_support_mass"),
        ("sc_log_support_mass", "sc_log_support_mass"),
        ("sc_sampler_head_mass", "sc_sampler_head_mass"),
        ("sc_train_head_mass", "sc_train_head_mass"),
        ("sc_support_aligned", "sc_support_aligned"),
        ("sc_support_unknown", "sc_support_unknown"),
    ):
        if src_key in model_output and dst_key not in sc_extras:
            sc_extras[dst_key] = no_padding_2_padding(model_output[src_key], data)

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    # select fields and convert to padded tensor
    fields = ["response_mask", "old_log_probs", "advantages"]
    if "rollout_is_weights" in data:
        fields.append("rollout_is_weights")
    if "ref_log_prob" in data:
        fields.append("ref_log_prob")
    if "turn_ids" in data:
        fields.append("turn_ids")
    data = data.select(*fields).to_padded_tensor()

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)
    turn_ids = data.get("turn_ids", None)
    if turn_ids is not None:
        if turn_ids.shape != response_mask.shape:
            raise ValueError(
                f"ppo_loss fail-closed: turn_ids shape {tuple(turn_ids.shape)} != response_mask {tuple(response_mask.shape)}"
            )
        if turn_ids.dtype == torch.bool or turn_ids.is_floating_point() or turn_ids.is_complex():
            raise ValueError(f"ppo_loss fail-closed: turn_ids must have integer dtype, got {turn_ids.dtype}")
        turn_ids = torch.where(response_mask, turn_ids.to(torch.long), torch.full_like(turn_ids, -1, dtype=torch.long))

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")
    if str(loss_mode).startswith("async_"):
        from gate5b.register import register_plugin

        register_plugin()

    policy_loss_fn = get_policy_loss_fn(loss_mode)
    fn_params = inspect.signature(policy_loss_fn).parameters
    policy_loss_kwargs = {}
    if sc_outputs and "sc_correction" in fn_params:
        policy_loss_kwargs["sc_correction"] = sc_outputs["sc_correction"]
    if "sc_extras" in fn_params:
        if sc_extras:
            rc_cfg = config.policy_loss.get("rollout_correction", None) or {}
            if str(loss_mode) == "async_rsc_cispo":
                gran = str(rc_cfg.get("cispo_granularity", "auto") or "auto").strip().lower()
                sc_extras["sc_unit_weighted"] = (gran == "turn") or (gran == "auto" and turn_ids is not None)
            policy_loss_kwargs["sc_extras"] = sc_extras
    if turn_ids is not None and "turn_ids" in fn_params:
        policy_loss_kwargs["turn_ids"] = turn_ids

    pg_loss, pg_metrics = policy_loss_fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
        rollout_is_weights=rollout_is_weights,
        **policy_loss_kwargs,
    )

    raw_pg_metrics = dict(pg_metrics) if isinstance(pg_metrics, dict) else {}
    # AggregationType.MEAN for token-mean pg metrics; partial-sum loss scalars
    # (pg_loss / kl_loss) must use metric_aggregation to match dp_size scaling;
    # *_max metrics use AggregationType.MAX. Skip unprefixed keys when an explicit
    # actor/<key> is already present to avoid rename_dict("actor/") overwrite collisions.
    sum_metric_keys = {"pg_loss", "kl_loss", "actor/gate5b_kl_loss", "actor/gate5b_pg_loss"}
    for m_key, m_val in raw_pg_metrics.items():
        if not m_key.startswith("actor/") and (f"actor/{m_key}" in raw_pg_metrics or m_key in ("pg_loss", "sc_train_head_mass")):
            continue
        if isinstance(m_val, Metric):
            metrics[m_key] = m_val
        elif isinstance(m_val, (int, float)) and not isinstance(m_val, bool):
            if m_key in sum_metric_keys:
                agg = metric_aggregation
            elif m_key.endswith("_max"):
                agg = AggregationType.MAX
            else:
                agg = AggregationType.MEAN
            metrics[m_key] = Metric(value=m_val, aggregation=agg)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    if "pg_loss" in raw_pg_metrics and "actor/gate5b_pg_loss" not in metrics:
        metrics["actor/gate5b_pg_loss"] = Metric(value=raw_pg_metrics["pg_loss"], aggregation=metric_aggregation)
    if "kl_loss" in raw_pg_metrics and "actor/gate5b_kl_loss" not in metrics:
        metrics["actor/gate5b_kl_loss"] = Metric(value=raw_pg_metrics["kl_loss"], aggregation=metric_aggregation)
    if "d_kl_rev_in" in raw_pg_metrics and "actor/gate5b_d_kl_rev_in" not in metrics:
        metrics["actor/gate5b_d_kl_rev_in"] = Metric(value=raw_pg_metrics["d_kl_rev_in"], aggregation=AggregationType.MEAN)
    if "leak_barrier" in raw_pg_metrics and "actor/gate5b_leak_barrier" not in metrics:
        metrics["actor/gate5b_leak_barrier"] = Metric(value=raw_pg_metrics["leak_barrier"], aggregation=AggregationType.MEAN)
    # Response tokens whose update-forward log-prob is not bitwise equal to old_log_probs. The count is
    # summed across microbatches; it is scaled by dp_size so the worker's DP mean yields the global count.
    old_logprobs_mismatch = ((log_prob.float() != old_log_prob.float()) & response_mask).sum()
    metrics["actor/old_logprobs_mismatch_count"] = Metric(
        value=old_logprobs_mismatch * config.global_batch_info["dp_size"], aggregation=AggregationType.SUM
    )
    if sc_outputs:
        for key in (
            "sc_sampler_head_mass",
            "sc_train_head_mass",
            "sc_support_aligned",
            "sc_sampler_tail_mass",
            "sc_support_unknown",
        ):
            if key not in sc_outputs:
                continue
            if key in ("sc_support_aligned", "sc_sampler_tail_mass", "sc_support_unknown"):
                # Sum globally normalized token contributions across microbatches; the
                # worker's DP mean then yields a token-weighted fraction, even for uneven rows.
                global_tokens = config.global_batch_info["batch_num_tokens"]
                value = agg_loss(
                    sc_outputs[key],
                    response_mask,
                    "token-mean",
                    dp_size=config.global_batch_info["dp_size"],
                    batch_num_tokens=global_tokens,
                )
                aggregation = AggregationType.SUM if global_tokens is not None else AggregationType.MEAN
            else:
                value = masked_mean(sc_outputs[key], response_mask)
                aggregation = AggregationType.MEAN
            metrics[f"actor/{key}"] = Metric(value=value, aggregation=aggregation)
    policy_loss = pg_loss

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # add kl loss
    if config.use_kl_loss:
        ref_log_prob = data["ref_log_prob"]
        # compute kl loss
        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
        kl_loss = agg_loss(
            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["kl_coef"] = config.kl_loss_coef

    rc_cfg = config.policy_loss.get("rollout_correction", None) or {}
    sc_enabled = bool(rc_cfg.get("score_centering", False))
    legacy_bypass_sc = (str(loss_mode) == "bypass_mode" and sc_enabled)
    if not legacy_bypass_sc and (
        os.environ.get("GATE5B_ENABLE_PLUGIN") == "1" or str(loss_mode).startswith("async_")
    ):
        from gate5b.rsc_tis import emit_unified_actor_telemetry

        emit_unified_actor_telemetry(
            config=config,
            loss_mode=str(loss_mode),
            model_output=raw_model_output,
            data=raw_data,
            response_mask=response_mask,
            log_prob=log_prob,
            old_log_prob=old_log_prob,
            pg_metrics=raw_pg_metrics,
            sc_extras=sc_extras,
            step_wall_sec=time.perf_counter() - t0,
        )

    return policy_loss, metrics


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = no_padding_2_padding(model_output["values"], data)  # (bsz, response_length)

    # Normalize the value loss over the global mini-batch (dp_size / batch_num_tokens /
    # global_batch_size) instead of the local micro-batch, so the accumulated critic gradient is
    # invariant to how the mini-batch is split into micro-batches (as the actor's ppo_loss does).
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]
    global_batch_size = data["global_batch_size"]

    # When the loss is normalized over the global batch, each micro-batch contributes a partial sum,
    # so the loss metric must be aggregated with SUM to reflect the global-batch mean.
    if (
        dp_size > 1
        or batch_num_tokens is not None
        or global_batch_size is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    # select fields and convert to padded tensor
    data = data.select("values", "returns", "response_mask").to_padded_tensor()
    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
        dp_size=dp_size,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=config.loss_scale_factor,
    )

    metrics = {
        "critic/vf_loss": Metric(value=vf_loss, aggregation=metric_aggregation),
        "critic/vf_clipfrac": vf_clipfrac.detach().item(),
        "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
    }

    return vf_loss, metrics
