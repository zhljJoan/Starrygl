from __future__ import annotations

import torch
from torch import Tensor, nn

from starrygl.batch import Batch

from ._graph_ops import edge_rows, feature_for_window, first_block, is_edge_task, is_node_task
from .base import ModelOutput, StarryModel, StateDelta
from .layers import EdgePredictor, IdentityNormLayer, TGNMemoryUpdater
from .tgn import (
    _edge_features,
    _edge_scores,
    _event_memory_values,
    _fit_last_dim,
    _input_project,
    _memory_filter_metadata,
    _memory_update_timestamps,
    _shared_filter_index,
    _state_tensor,
    _state_timestamp,
    _state_value_for_layout,
)


class APANModel(StarryModel):
    """APAN-style CTDG memory model with neighbor-delivered mailbox messages."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        node_output_dim: int | None = None,
        edge_dim: int = 0,
        time_dim: int = 100,
        mailbox_size: int = 10,
        transformer_heads: int = 2,
        dropout: float = 0.1,
        att_dropout: float = 0.1,
        memory_filter: bool = False,
        filter_num_rows: int | None = None,
        historical_mix: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.edge_dim = int(edge_dim)
        self.mailbox_size = max(1, int(mailbox_size))
        self.input = nn.Linear(int(in_dim), self.hidden_dim)
        self.message_dim = 2 * self.hidden_dim + self.edge_dim
        self.memory = TGNMemoryUpdater(
            memory_dim=self.hidden_dim,
            message_dim=self.mailbox_size * self.message_dim,
            time_dim=int(time_dim),
            node_dim=self.hidden_dim,
            combine_node_feature=False,
            memory_update="transformer",
            memory_filter=bool(memory_filter),
            filter_num_rows=int(filter_num_rows or 1),
            historical_mix=float(historical_mix),
            mailbox_size=self.mailbox_size,
            transformer_heads=int(transformer_heads),
            dropout=float(dropout),
            att_dropout=float(att_dropout),
        )
        self.norm = IdentityNormLayer(self.hidden_dim)
        del out_dim
        self.node_head = nn.Linear(self.hidden_dim, int(node_output_dim)) if node_output_dim is not None else None
        self.edge_predictor = EdgePredictor(self.hidden_dim)

    def encode(self, batch: Batch) -> ModelOutput:
        z = None
        updated_memory = None
        state_aux: dict[str, Tensor] = {}
        block = first_block(batch)
        model_layer_edge_count = 0
        model_layer_block_count = 0
        for window_id, layer_blocks in enumerate(batch.iter_mfgs()):
            block = layer_blocks[0]
            model_layer_edge_count += int(block.edge_ids.numel())
            model_layer_block_count += 1
            x = _input_project(self.input, feature_for_window(batch, "x", window_id).float())
            memory = _state_tensor(batch, "node_memory", x, self.hidden_dim)
            memory_ts = _state_timestamp(batch, "node_memory_ts", x, int(memory.shape[0]))
            node_ts = _memory_update_timestamps(batch, block, x, int(memory.shape[0]))
            mem_input = _apan_memory_input(batch, x, memory, self.message_dim, self.mailbox_size)
            shared_mask, shared_rows = _shared_filter_index(batch, block, int(memory.shape[0]), x.device)
            updated_memory, h, state_aux = self.memory(
                node_feat=x,
                memory=memory,
                memory_ts=memory_ts,
                node_ts=node_ts,
                mem_input=mem_input,
                historical_memory=_state_value_for_layout(
                    batch,
                    "node_memory_historical",
                    int(memory.shape[0]),
                ),
                shared_mask=shared_mask,
                shared_rows=shared_rows,
            )
            z = self.norm(h)
        assert z is not None and updated_memory is not None
        logits = self.node_head(z) if self.node_head is not None and is_node_task(batch) else None
        aux = _edge_scores(batch, block, z, self.edge_predictor) if is_edge_task(batch) else {}
        aux.update(state_aux)
        aux["model_layer_edge_count"] = model_layer_edge_count
        aux["model_layer_block_count"] = model_layer_block_count
        return ModelOutput(embeddings=z, logits=logits, state_embeddings=updated_memory, aux=aux)

    def state_update(self, batch: Batch, output: ModelOutput) -> StateDelta | None:
        block = first_block(batch)
        state = output.state_embeddings
        if state is None:
            return None
        values = _event_memory_values(batch, block, state)
        if values is None:
            return None
        node_ids, rows, event_ts = values
        timestamps = output.aux.get("memory_node_ts")
        node_ts = event_ts if event_ts is not None else None if timestamps is None else timestamps.index_select(0, rows.to(device=timestamps.device))
        metadata: dict[str, Tensor] = _memory_filter_metadata(output, block, state, timestamps)
        mailbox_update = _apan_mailbox_update_values(batch, block, state, self.edge_dim)
        if mailbox_update is not None:
            mailbox_nodes, mailbox_messages, mailbox_ts = mailbox_update
            metadata["mailbox_nodes"] = mailbox_nodes.detach()
            metadata["mailbox_messages"] = mailbox_messages.detach()
            metadata["mailbox_timestamps"] = mailbox_ts.detach()
        return StateDelta(kind="node_memory", node_ids=node_ids, values=state.detach().index_select(0, rows), timestamps=node_ts, metadata=metadata)

    def clear_filter(self) -> None:
        self.memory.clear_filter()


def _apan_memory_input(batch: Batch, like: Tensor, memory: Tensor, message_dim: int, mailbox_size: int) -> Tensor:
    mailbox = _state_value_for_layout(batch, "mailbox", int(memory.shape[0]))
    expected = int(message_dim) * int(mailbox_size)
    if mailbox is not None:
        mailbox = mailbox.to(device=like.device, dtype=like.dtype).reshape(int(memory.shape[0]), -1)
        return _fit_last_dim(mailbox, expected)
    return like.new_zeros((int(memory.shape[0]), expected))


def _apan_mailbox_update_values(batch: Batch, block, embeddings: Tensor, edge_dim: int) -> tuple[Tensor, Tensor, Tensor] | None:
    src, dst = edge_rows(block, device=embeddings.device)
    if int(src.numel()) == 0:
        return None
    src_memory = embeddings.index_select(0, src)
    dst_memory = embeddings.index_select(0, dst)
    edge_feat = _edge_features(batch, block, embeddings.device, embeddings.dtype, int(edge_dim))
    messages = torch.cat((src_memory, dst_memory, edge_feat), dim=1)
    nodes = block.dst_nodes.to(device=embeddings.device).long().index_select(0, dst)
    ts = block.edata.get("ts")
    if ts is None:
        ts = batch.features.get("edge_ts")
        if isinstance(ts, (tuple, list)):
            ts = ts[0]
    if isinstance(ts, Tensor) and int(ts.shape[0]) != int(block.num_edges):
        ts = ts.index_select(0, block.edge_ids.to(device=ts.device).long())
    if ts is None:
        target = batch.targets.get("task") if isinstance(batch.targets, dict) else None
        target_ts = getattr(target, "target_ts", None)
        fill = float(target_ts.reshape(-1)[-1].detach().cpu().item()) if isinstance(target_ts, Tensor) and int(target_ts.numel()) else 0.0
        ts = embeddings.new_full((int(src.numel()),), fill)
    else:
        ts = ts.to(device=embeddings.device, dtype=embeddings.dtype).reshape(-1)
    unique_nodes, inverse = torch.unique(nodes, sorted=True, return_inverse=True)
    if int(unique_nodes.numel()) == int(nodes.numel()):
        return nodes, messages, ts
    pos = torch.arange(int(nodes.numel()), dtype=torch.long, device=nodes.device)
    latest = torch.full((int(unique_nodes.numel()),), -1, dtype=torch.long, device=nodes.device)
    latest.scatter_reduce_(0, inverse, pos, reduce="amax", include_self=True)
    return (
        unique_nodes,
        messages.index_select(0, latest.to(device=messages.device)),
        ts.index_select(0, latest.to(device=ts.device)),
    )


__all__ = ["APANModel"]
