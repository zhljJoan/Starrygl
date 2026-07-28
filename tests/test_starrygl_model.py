import torch

import starrygl as sg
from starrygl.model._graph_ops import edge_endpoint_embeddings
from starrygl.model.tgcn import _cat_gate, _linear_cat
from starrygl.model.layers import (
    EdgePredictor,
    IdentityNormLayer,
    JODIETimeEmbedding,
    MemoryChangeFilter,
    TGNMemoryUpdater,
    TemporalTransformerAttentionLayer,
    TimeEncode,
)


def _event_batch() -> sg.Batch:
    graph = sg.graph_block_from_coo(
        src=torch.tensor([0, 1, 2]),
        dst=torch.tensor([1, 2, 0]),
        edge_ids=torch.tensor([0, 1, 2]),
        num_nodes=3,
        format="coo",
    )
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([0, 1]),
        target_ts=torch.tensor([0.0, 1.0]),
        target_owner=torch.zeros(2, dtype=torch.long),
        pos_src=torch.tensor([0, 1]),
        pos_dst=torch.tensor([1, 2]),
        neg_src=torch.tensor([0, 1]),
        neg_dst=torch.tensor([2, 0]),
        edge_ids=torch.tensor([0, 1]),
    )
    return sg.Batch(
        mode="event",
        graph=graph,
        mfgs=((graph,),),
        features={"x": (torch.ones(3, 3),)},
        state={"node_memory": torch.zeros(3, 5)},
        targets={"task": target},
    )


def _snapshot_batch() -> sg.Batch:
    graph = sg.graph_block_from_coo(
        src=torch.tensor([0, 1, 2]),
        dst=torch.tensor([1, 2, 0]),
        edge_ids=torch.tensor([0, 1, 2]),
        num_nodes=3,
        format="csc",
    )
    target = sg.TaskTarget(
        target_kind="node",
        target_ids=torch.tensor([0, 1, 2]),
        target_ts=torch.tensor([2.0, 2.0, 2.0]),
        target_owner=torch.zeros(3, dtype=torch.long),
        label=torch.tensor([0, 1, 0]),
        node_ids=torch.tensor([0, 1, 2]),
    )
    return sg.Batch(
        mode="snapshot",
        graph=graph,
        mfgs=((graph,),),
        features={"x": (torch.ones(3, 3),)},
        state={"node_recurrent": torch.zeros(3, 5)},
        targets={"task": target},
    )


def _two_window_two_layer_batch(mode: str = "snapshot") -> sg.Batch:
    graph = sg.graph_block_from_coo(
        src=torch.tensor([0, 1, 2]),
        dst=torch.tensor([1, 2, 0]),
        edge_ids=torch.tensor([0, 1, 2]),
        num_nodes=3,
        format="coo",
    )
    edge_target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([0, 1]),
        target_ts=torch.tensor([1.0, 2.0]),
        target_owner=torch.zeros(2, dtype=torch.long),
        pos_src=torch.tensor([0, 1]),
        pos_dst=torch.tensor([1, 2]),
        neg_src=torch.tensor([0, 1]),
        neg_dst=torch.tensor([2, 0]),
        edge_ids=torch.tensor([0, 1]),
    )
    node_target = sg.TaskTarget(
        target_kind="node",
        target_ids=torch.tensor([0, 1, 2]),
        target_ts=torch.tensor([2.0, 2.0, 2.0]),
        target_owner=torch.zeros(3, dtype=torch.long),
        label=torch.tensor([0, 1, 0]),
        node_ids=torch.tensor([0, 1, 2]),
    )
    return sg.Batch(
        mode=mode,
        graph=graph,
        mfgs=((graph, graph), (graph, graph)),
        features={"x": (torch.ones(3, 3), torch.full((3, 3), 2.0))},
        state={"node_memory": torch.zeros(3, 5), "node_recurrent": torch.zeros(3, 5)},
        targets={"task": edge_target if mode == "event" else node_target},
        num_layers=2,
    )


def _backward(output: sg.ModelOutput) -> None:
    loss = output.embeddings.sum()
    if output.logits is not None:
        loss = loss + output.logits.sum()
    if "pos_score" in output.aux:
        loss = loss + output.aux["pos_score"].sum()
    if "neg_score" in output.aux:
        loss = loss + output.aux["neg_score"].sum()
    loss.backward()


def test_temporal_layers_are_reusable_model_components() -> None:
    assert TimeEncode(4)(torch.tensor([0.0, 1.0])).shape == (2, 4)
    assert IdentityNormLayer(5)(torch.ones(2, 5)).shape == (2, 5)
    assert JODIETimeEmbedding(5)(torch.ones(2, 5), torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])).shape == (2, 5)
    assert MemoryChangeFilter(num_rows=3, dim=5).estimate(torch.tensor([0, 2])).shape == (2, 5)
    pos, neg = EdgePredictor(5)(torch.ones(2, 5), torch.ones(2, 5), h_neg_dst=torch.ones(4, 5), neg_samples=2)
    assert pos.shape == (2,)
    assert neg is not None
    assert neg.shape == (4,)
    updater = TGNMemoryUpdater(
        memory_dim=5,
        message_dim=10,
        time_dim=4,
        node_dim=5,
        combine_node_feature=True,
        memory_update="gru",
        memory_filter=False,
        filter_num_rows=1,
        historical_mix=0.5,
    )
    assert updater is not None
    layer = TemporalTransformerAttentionLayer(
        node_dim=5,
        edge_dim=2,
        time_dim=4,
        num_heads=1,
        out_dim=5,
        dropout=0.0,
        att_dropout=0.0,
    )
    assert layer is not None


def test_edge_predictor_triplet_matches_tgl_negative_order() -> None:
    predictor = EdgePredictor(2)
    with torch.no_grad():
        predictor.src_fc.weight.copy_(torch.eye(2))
        predictor.src_fc.bias.zero_()
        predictor.dst_fc.weight.copy_(torch.eye(2))
        predictor.dst_fc.bias.zero_()
        predictor.out_fc.weight.copy_(torch.tensor([[1.0, 10.0]]))
        predictor.out_fc.bias.zero_()
    h_pos_src = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    h_pos_dst = torch.zeros(2, 2)
    h_neg_dst = torch.zeros(4, 2)

    _, neg = predictor(h_pos_src, h_pos_dst, h_neg_dst=h_neg_dst, neg_samples=2)

    assert neg is not None
    assert torch.equal(neg.detach(), torch.tensor([1.0, 2.0, 1.0, 2.0]))


def test_tgcn_linear_cat_matches_explicit_cat() -> None:
    torch.manual_seed(3)
    linear = torch.nn.Linear(8, 5)
    left = torch.randn(7, 3, requires_grad=True)
    right = torch.randn(7, 5, requires_grad=True)
    expected = linear(_cat_gate(left, right))
    actual = _linear_cat(linear, left, right)

    assert torch.allclose(actual, expected)
    actual.sum().backward(retain_graph=True)
    left_grad = left.grad.clone()
    right_grad = right.grad.clone()
    left.grad.zero_()
    right.grad.zero_()
    expected.sum().backward()
    assert torch.allclose(left.grad, left_grad)
    assert torch.allclose(right.grad, right_grad)


def test_edge_endpoint_collect_route_overrides_block_rows() -> None:
    graph = sg.graph_block_from_coo(
        src=torch.tensor([0]),
        dst=torch.tensor([0]),
        edge_ids=torch.tensor([0]),
        num_nodes=1,
        format="coo",
    )
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([10, 11]),
        target_owner=torch.zeros(2, dtype=torch.long),
        pos_src=torch.tensor([100, 101]),
        pos_dst=torch.tensor([200, 201]),
        neg_dst=torch.tensor([300, 301]),
        target_route=sg.TargetRoute(
            endpoint_collect=sg.EndpointCollectRoute(
                num_endpoints=6,
                groups={"pos_src": (0, 2), "pos_dst": (2, 4), "neg_dst": (4, 6)},
                local_endpoint_rows=torch.arange(6),
                local_embedding_rows=torch.tensor([1, 0, 3, 2, 5, 4]),
            )
        ),
    )
    batch = sg.Batch(
        mode="snapshot",
        graph=graph,
        mfgs=((graph,),),
        features={"x": (torch.ones(1, 2),)},
        targets={"task": target},
    )
    embeddings = torch.tensor(
        [
            [10.0, 0.0],
            [11.0, 0.0],
            [20.0, 0.0],
            [21.0, 0.0],
            [30.0, 0.0],
            [31.0, 0.0],
        ]
    )

    endpoints = edge_endpoint_embeddings(batch, graph, embeddings)

    assert endpoints is not None
    assert torch.equal(endpoints["pos_src"], torch.tensor([[11.0, 0.0], [10.0, 0.0]]))
    assert torch.equal(endpoints["pos_dst"], torch.tensor([[21.0, 0.0], [20.0, 0.0]]))
    assert torch.equal(endpoints["neg_dst"], torch.tensor([[31.0, 0.0], [30.0, 0.0]]))


def test_edge_endpoint_collect_empty_target_is_materializable() -> None:
    graph = sg.graph_block_from_coo(
        src=torch.tensor([0]),
        dst=torch.tensor([0]),
        edge_ids=torch.tensor([0]),
        num_nodes=1,
        format="coo",
    )
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.empty(0, dtype=torch.long),
        target_owner=torch.empty(0, dtype=torch.long),
        pos_src=torch.empty(0, dtype=torch.long),
        pos_dst=torch.empty(0, dtype=torch.long),
        target_route=sg.TargetRoute(
            endpoint_collect=sg.EndpointCollectRoute(
                num_endpoints=0,
                groups={"pos_src": (0, 0), "pos_dst": (0, 0)},
                local_endpoint_rows=torch.empty(0, dtype=torch.long),
                local_embedding_rows=torch.empty(0, dtype=torch.long),
                remote_endpoint_nodes=torch.empty(0, dtype=torch.long),
                remote_endpoint_rows=torch.empty(0, dtype=torch.long),
                node_dist_index=torch.zeros(1, dtype=torch.long),
            )
        ),
    )
    batch = sg.Batch(
        mode="snapshot",
        graph=graph,
        mfgs=((graph,),),
        features={"x": (torch.ones(1, 2),)},
        targets={"task": target},
    )

    endpoints = edge_endpoint_embeddings(batch, graph, torch.ones(1, 2))

    assert endpoints is not None
    assert endpoints["pos_src"].shape == (0, 2)
    assert endpoints["pos_dst"].shape == (0, 2)


def test_tgat_event_batch_forward_backward() -> None:
    model = sg.TGATModel(in_dim=3, hidden_dim=5, out_dim=2, num_layers=1)
    batch = _event_batch()

    output = model.encode(batch)
    _backward(output)

    assert output.embeddings.shape == (3, 5)
    assert output.logits is None
    assert output.aux["pos_score"].shape == (2,)
    assert output.aux["neg_score"].shape == (2,)
    assert model.state_update(batch, output) is None


def test_tgat_compact_frontier_uses_second_sampled_block_and_second_layer() -> None:
    class CountingLayer(torch.nn.Module):
        def __init__(self, layer_id: int) -> None:
            super().__init__()
            self.layer_id = int(layer_id)
            self.calls = []

        def forward(self, block, h, edge_feat, edge_dt):
            self.calls.append(
                {
                    "edge_ids": block.edge_ids.detach().clone(),
                    "src_nodes": block.src_nodes.detach().clone(),
                    "edge_feat_shape": tuple(edge_feat.shape),
                    "edge_dt_shape": tuple(edge_dt.shape),
                }
            )
            return h.new_full((int(block.dst_nodes.numel()), int(h.shape[1])), float(self.layer_id + 1))

    block0 = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1, 2]),
        dst_nodes=torch.tensor([0, 1]),
        edge_ids=torch.tensor([10, 11]),
        format="coo",
        row=torch.tensor([1, 2]),
        col=torch.tensor([0, 1]),
        num_src=3,
        num_dst=2,
        edata={"edge_feat": torch.ones(2, 4), "dt": torch.ones(2)},
    )
    block1 = sg.GraphBlock(
        src_nodes=torch.tensor([1, 2, 3]),
        dst_nodes=torch.tensor([2, 3]),
        edge_ids=torch.tensor([20, 21]),
        format="coo",
        row=torch.tensor([0, 1]),
        col=torch.tensor([0, 1]),
        num_src=3,
        num_dst=2,
        edata={"edge_feat": torch.ones(2, 4) * 2.0, "dt": torch.ones(2)},
    )
    model = sg.TGATModel(in_dim=3, hidden_dim=4, out_dim=2, edge_dim=4, num_layers=2)
    model.layers = torch.nn.ModuleList([CountingLayer(0), CountingLayer(1)])
    batch = sg.Batch(
        mode="event",
        graph=block0,
        mfgs=((block0, block1),),
        features={"x": (torch.arange(12, dtype=torch.float32).reshape(4, 3),)},
        targets={},
    )

    output = model.encode(batch)

    assert len(model.layers[0].calls) == 2
    assert torch.equal(model.layers[0].calls[0]["edge_ids"], torch.tensor([10, 11]))
    assert torch.equal(model.layers[0].calls[1]["edge_ids"], torch.tensor([20, 21]))
    assert len(model.layers[1].calls) == 1
    assert torch.equal(model.layers[1].calls[0]["edge_ids"], torch.tensor([10, 11]))
    assert model.layers[1].calls[0]["edge_feat_shape"] == (2, 4)
    assert output.embeddings.shape == (2, 3)
    assert torch.all(output.embeddings == 2.0)


def test_tgat_node_batch_skips_edge_scores() -> None:
    model = sg.TGATModel(in_dim=3, hidden_dim=5, out_dim=2, num_layers=1)
    output = model.encode(_snapshot_batch())

    assert output.logits is not None
    assert output.logits.shape == (3, 2)
    assert "pos_score" not in output.aux
    assert "neg_score" not in output.aux


def test_tgn_event_batch_forward_backward_and_state_delta() -> None:
    model = sg.TGNModel(in_dim=3, hidden_dim=5, out_dim=2)
    batch = _event_batch()

    output = model.encode(batch)
    _backward(output)
    delta = model.state_update(batch, output)

    assert output.embeddings.shape == (3, 5)
    assert output.logits is None
    assert output.aux["pos_score"].shape == (2,)
    assert output.aux["neg_score"].shape == (2,)
    assert delta is not None
    assert delta.kind == "node_memory"
    assert torch.equal(delta.node_ids, torch.tensor([0, 1, 2]))
    assert delta.values.shape == (3, 5)


def test_tgn_state_update_uses_prepared_state_write_mask() -> None:
    model = sg.TGNModel(in_dim=3, hidden_dim=5, out_dim=2)
    batch = _event_batch()
    batch.targets["runtime"] = {
        "state_write_mask": torch.tensor([1, 2], dtype=torch.uint8),
    }

    output = model.encode(batch)
    delta = model.state_update(batch, output)

    assert delta is not None
    assert delta.kind == "node_memory"
    assert torch.equal(delta.node_ids.cpu(), torch.tensor([0, 2]))
    assert delta.timestamps is not None
    assert torch.equal(delta.timestamps.cpu(), torch.tensor([0.0, 1.0]))


def test_tgn_state_update_emits_mailbox_payload() -> None:
    model = sg.TGNModel(in_dim=3, hidden_dim=5, out_dim=2)
    batch = _event_batch()

    output = model.encode(batch)
    delta = model.state_update(batch, output)

    assert delta is not None
    assert torch.equal(delta.metadata["mailbox_nodes"].cpu(), torch.tensor([0, 1, 1, 2]))
    assert delta.metadata["mailbox_messages"].shape == (4, 10)
    assert torch.equal(delta.metadata["mailbox_timestamps"].cpu(), torch.tensor([0.0, 1.0, 0.0, 1.0]))


def test_tgn_mailbox_uses_explicit_positive_edge_features() -> None:
    model = sg.TGNModel(in_dim=3, hidden_dim=5, out_dim=2, edge_dim=1)
    batch = _event_batch()
    batch.features = {
        "x": batch.features["x"],
        "pos_edge_feat": (torch.tensor([[9.0], [8.0]]),),
    }

    output = model.encode(batch)
    delta = model.state_update(batch, output)

    assert delta is not None
    assert delta.metadata["mailbox_messages"].shape == (4, 11)
    assert torch.equal(delta.metadata["mailbox_messages"][:, -1].detach().cpu(), torch.tensor([9.0, 8.0, 9.0, 8.0]))


def test_tgn_optional_node_head_is_explicit() -> None:
    model = sg.TGNModel(in_dim=3, hidden_dim=5, out_dim=2, node_output_dim=4)
    batch = _snapshot_batch()
    batch.state = {"node_memory": torch.zeros(3, 5)}
    output = model.encode(batch)

    assert output.logits is not None
    assert output.logits.shape == (3, 4)
    assert "pos_score" not in output.aux
    assert "neg_score" not in output.aux


def test_tgn_uses_time_edge_features_and_shared_filter() -> None:
    batch = _event_batch()
    graph = batch.graph
    assert graph is not None
    graph.edata["f"] = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    graph.edata["delta_t"] = torch.tensor([0.5, 1.0, 1.5])
    graph.srcdata["ts"] = torch.tensor([10.0, 20.0, 30.0])
    batch.state = {
        "node_memory": torch.zeros(3, 5),
        "node_memory_ts": torch.tensor([0.0, 1.0, 2.0]),
        "mailbox_ts": torch.tensor([[4.0], [5.0], [6.0]]),
        "node_memory_historical": torch.full((3, 5), 0.25),
        "node_memory_shared_mask": torch.tensor([True, False, True]),
        "node_memory_shared_rows": torch.tensor([0, 2]),
    }
    model = sg.TGNModel(
        in_dim=3,
        hidden_dim=5,
        out_dim=2,
        edge_dim=2,
        time_dim=4,
        memory_filter=True,
        filter_num_rows=3,
    )

    output = model.encode(batch)
    _backward(output)
    delta = model.state_update(batch, output)

    assert output.embeddings.shape == (3, 5)
    assert output.aux["memory_node_ts"].tolist() == [4.0, 5.0, 6.0]
    assert "memory_filter_change" in output.aux
    assert delta is not None
    assert delta.timestamps is not None
    assert delta.metadata["memory_filter_rows"].tolist() == [0, 2]
    assert delta.metadata["memory_filter_node_ids"].tolist() == [0, 2]
    assert delta.metadata["memory_filter_values"].shape == (2, 5)
    assert delta.metadata["memory_filter_timestamps"].tolist() == [4.0, 6.0]


def test_models_execute_window_layer_mfgs() -> None:
    tgn = sg.TGNModel(in_dim=3, hidden_dim=5, out_dim=2, num_layers=2)
    tgn_out = tgn.encode(_two_window_two_layer_batch("event"))
    assert tgn_out.embeddings.shape == (3, 5)
    assert tgn_out.logits is None
    assert tgn_out.aux["pos_score"].shape == (2,)

    tgcn = sg.TGCNModel(in_dim=3, hidden_dim=5, out_dim=2, num_layers=2)
    tgcn_out = tgcn.encode(_two_window_two_layer_batch("snapshot"))
    assert tgcn_out.embeddings.shape == (3, 5)
    assert tgcn_out.logits is not None

    dcrnn = sg.DCRNNModel(in_dim=3, hidden_dim=5, out_dim=2, num_layers=2, diffusion_steps=1)
    dcrnn_out = dcrnn.encode(_two_window_two_layer_batch("snapshot"))
    assert dcrnn_out.embeddings.shape == (3, 5)
    assert dcrnn_out.logits is not None

    mpnn = sg.MPNNLSTMModel(in_dim=3, hidden_dim=5, out_dim=2, num_layers=2)
    mpnn_out = mpnn.encode(_two_window_two_layer_batch("snapshot"))
    assert mpnn_out.embeddings.shape == (3, 5)
    assert mpnn_out.logits is not None


def test_gcnconv_dgl_kernel_matches_torch_path() -> None:
    torch.manual_seed(17)
    block = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1, 2, 3]),
        dst_nodes=torch.tensor([0, 1, 2]),
        edge_ids=torch.tensor([0, 1, 2, 3]),
        format="csc",
        indptr=torch.tensor([0, 2, 3, 4]),
        indices=torch.tensor([0, 3, 1, 2]),
        num_src=4,
        num_dst=3,
        edata={
            "gcn_norm": torch.tensor([0.5, 0.25, 1.0, 0.75]),
            "self_gcn_norm": torch.tensor([1.0, 0.8, 0.6]),
        },
    )
    dgl_block = sg.GraphBlock(
        src_nodes=block.src_nodes,
        dst_nodes=block.dst_nodes,
        edge_ids=block.edge_ids,
        format=block.format,
        indptr=block.indptr,
        indices=block.indices,
        num_src=block.num_src,
        num_dst=block.num_dst,
        edata={name: value.clone() for name, value in block.edata.items()},
    )
    dgl_block.cache["use_dgl_gcn"] = True
    base = sg.GCNConv(4, 3, bias=True)
    dgl_conv = sg.GCNConv(4, 3, bias=True)
    dgl_conv.load_state_dict(base.state_dict())
    x0 = torch.randn(4, 4, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)

    out0 = base(block, x0)
    out1 = dgl_conv(dgl_block, x1)
    assert torch.allclose(out0, out1, atol=1e-5)

    out0.sum().backward()
    out1.sum().backward()
    assert torch.allclose(x0.grad, x1.grad, atol=1e-5)
    assert torch.allclose(base.weight.grad, dgl_conv.weight.grad, atol=1e-5)


def test_tgcn_snapshot_batch_forward_backward_and_state_delta() -> None:
    model = sg.TGCNModel(in_dim=3, hidden_dim=5, out_dim=2)
    batch = _snapshot_batch()

    output = model.encode(batch)
    _backward(output)
    delta = model.state_update(batch, output)

    assert output.embeddings.shape == (3, 5)
    assert output.logits is not None
    assert output.logits.shape == (3, 2)
    assert delta is None
    assert isinstance(model.input, torch.nn.Identity)
    assert model.gcn.convs[0].in_dim == 3
    assert model.gcn.convs[-1].out_dim == 15
    assert model.gcn.convs[0].add_self_loops is True
    assert model.update_gate.in_features == 10


def test_tgcn_persistent_state_is_explicit() -> None:
    model = sg.TGCNModel(in_dim=3, hidden_dim=5, out_dim=2, persist_state=True)
    batch = _snapshot_batch()

    output = model.encode(batch)
    delta = model.state_update(batch, output)

    assert delta is not None
    assert delta.kind == "node_recurrent"
    assert torch.equal(delta.node_ids, torch.tensor([0, 1, 2]))


def test_batch_local_window_scan_runs_tgcn_cell() -> None:
    batch = _two_window_two_layer_batch("snapshot")
    input_layer = torch.nn.Linear(3, 5)
    cells = (
        sg.TGCNLocalCell(hidden_dim=5, num_layers=2),
        sg.MPNNLSTMLocalCell(hidden_dim=5, num_layers=2),
    )

    for cell in cells:
        scan = sg.run_batch_local_window_scan(batch, input_project=input_layer, cell=cell)

        assert scan.embeddings.shape == (3, 5)
        assert scan.final_block is batch.mfgs[-1][-1]
        assert cell.reads_neighbor_state is False
        if isinstance(cell, sg.MPNNLSTMLocalCell):
            assert scan.state_embeddings.shape == (3, 20)
        else:
            assert scan.state_embeddings.shape == (3, 5)


def test_decoupled_window_dag_scan_matches_sync_scan_for_local_cells() -> None:
    torch.manual_seed(7)
    batch = _two_window_two_layer_batch("snapshot")
    input_layer = torch.nn.Linear(3, 5)
    cells = (
        sg.TGCNLocalCell(hidden_dim=5, num_layers=2),
        sg.MPNNLSTMLocalCell(hidden_dim=5, num_layers=2),
    )

    for cell in cells:
        sync = sg.run_batch_local_window_scan(batch, input_project=input_layer, cell=cell)
        dag = sg.run_decoupled_window_dag_scan(batch, input_project=input_layer, cell=cell)

        assert torch.allclose(dag.embeddings, sync.embeddings)
        assert torch.allclose(dag.state_embeddings, sync.state_embeddings)
        assert dag.final_block is sync.final_block


def test_batch_local_window_scan_pads_carried_state_across_chunk_windows() -> None:
    class _AddOneCell:
        reads_neighbor_state = False
        state_key = "node_recurrent"

        def materialize(self, blocks, src):
            block = blocks[-1]
            rows = int(block.num_dst)
            return {"state_like": src["x"].new_zeros((rows, 1))}, block

        def local_forward(self, block, src, dst):
            del block, src
            return dst["h_prev"] + 1.0

    first = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1]),
        dst_nodes=torch.tensor([0, 1]),
        edge_ids=torch.empty(0, dtype=torch.long),
        format="csc",
        indptr=torch.zeros(3, dtype=torch.long),
        indices=torch.empty(0, dtype=torch.long),
        num_src=2,
        num_dst=2,
    )
    second = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1, 2]),
        dst_nodes=torch.tensor([0, 1, 2]),
        edge_ids=torch.empty(0, dtype=torch.long),
        format="csc",
        indptr=torch.zeros(4, dtype=torch.long),
        indices=torch.empty(0, dtype=torch.long),
        num_src=3,
        num_dst=3,
    )
    batch = sg.Batch(
        mode="snapshot",
        mfgs=((first,), (second,)),
        features={"x": (torch.zeros(2, 1), torch.zeros(3, 1))},
        state={},
        targets={},
    )

    scan = sg.run_batch_local_window_scan(batch, input_project=torch.nn.Identity(), cell=_AddOneCell())

    assert torch.equal(scan.state_embeddings, torch.tensor([[2.0], [2.0], [1.0]]))
    assert scan.final_block is second


def test_coupled_window_scan_runs_dcrnn_cell() -> None:
    batch = _two_window_two_layer_batch("snapshot")
    for window in batch.mfgs:
        for block in window:
            block.cache["src_state_rows"] = torch.arange(int(block.num_src), dtype=torch.long)
            block.cache["dst_state_rows"] = torch.arange(int(block.num_dst), dtype=torch.long)
    input_layer = torch.nn.Linear(3, 5)
    cell = sg.DCRNNLocalCell(hidden_dim=5, num_layers=2, diffusion_steps=1)

    scan = sg.run_coupled_window_scan(
        batch,
        input_project=input_layer,
        cell=cell,
        state_materializer=sg.materialize_coupled_neighbor_state,
    )

    assert cell.reads_neighbor_state is True
    assert scan.embeddings.shape == (3, 5)
    assert scan.state_embeddings.shape == (3, 5)
    assert scan.final_block is batch.mfgs[-1][-1]


def test_dcrnn_cell_output_depends_on_neighbor_previous_state() -> None:
    torch.manual_seed(7)
    block = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1, 2]),
        dst_nodes=torch.tensor([0, 1]),
        edge_ids=torch.tensor([0]),
        format="coo",
        row=torch.tensor([2]),
        col=torch.tensor([0]),
        num_src=3,
        num_dst=2,
    )
    cell = sg.DCRNNLocalCell(hidden_dim=4, num_layers=1, diffusion_steps=2)
    x = torch.zeros(3, 4)
    h0 = torch.zeros(3, 4)
    h1 = h0.clone()
    h1[2] = torch.tensor([3.0, -2.0, 1.0, 0.5])

    out0, _ = cell.materialize((block,), {"x": x, "h_prev": h0})
    out1, _ = cell.materialize((block,), {"x": x, "h_prev": h1})

    assert not torch.allclose(out0["z"][0], out1["z"][0])


def test_dcrnn_diffusion_uses_snapshot_reverse_direction() -> None:
    block = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1]),
        dst_nodes=torch.tensor([0, 1]),
        edge_ids=torch.tensor([0]),
        format="csc",
        indptr=torch.tensor([0, 0, 1]),
        indices=torch.tensor([0]),
        num_src=2,
        num_dst=2,
    )
    block.cache["reverse_row"] = torch.tensor([1])
    block.cache["reverse_col"] = torch.tensor([0])
    conv = sg.DiffusionGraphConv(2, 2, diffusion_steps=2, bias=False)
    with torch.no_grad():
        conv.base_weight.zero_()
        conv.forward_weight.zero_()
        conv.reverse_weight.zero_()
        conv.reverse_weight[0].copy_(torch.eye(2))
    x = torch.tensor([[0.0, 0.0], [2.0, -1.0]])

    out = conv(block, x)

    assert torch.allclose(out[0], x[1])
    assert torch.allclose(out[1], torch.zeros_like(out[1]))


def test_snapshot_graph_block_carries_state_row_maps() -> None:
    from starrygl.runtime.snapshot import snapshot_row_to_graph_block

    block = snapshot_row_to_graph_block(
        {
            "src_nodes": torch.tensor([0, 1, 2]),
            "dst_nodes": torch.tensor([0, 1]),
            "edge_ids": torch.tensor([0, 1]),
            "indptr": torch.tensor([0, 1, 2]),
            "indices": torch.tensor([2, 0]),
            "route": {"send_sizes": (0,), "recv_sizes": (0,)},
        }
    )

    assert torch.equal(block.cache["src_state_rows"], torch.tensor([0, 1, 2]))
    assert torch.equal(block.cache["dst_state_rows"], torch.tensor([0, 1]))


def test_snapshot_graph_block_uses_source_node_rows_for_chunk_state() -> None:
    from starrygl.runtime.snapshot import snapshot_row_to_graph_block

    block = snapshot_row_to_graph_block(
        {
            "src_nodes": torch.tensor([5, 9, 12]),
            "dst_nodes": torch.tensor([5, 9]),
            "edge_ids": torch.tensor([0]),
            "indptr": torch.tensor([0, 1, 1]),
            "indices": torch.tensor([2]),
            "chunk_limited": True,
        }
    )

    assert torch.equal(block.cache["src_state_rows"], torch.tensor([5, 9, 12]))
    assert torch.equal(block.cache["dst_state_rows"], torch.tensor([5, 9]))


def test_snapshot_graph_block_carries_reverse_direction() -> None:
    from starrygl.runtime.snapshot import snapshot_row_to_graph_block

    block = snapshot_row_to_graph_block(
        {
            "src_nodes": torch.tensor([0, 1, 2]),
            "dst_nodes": torch.tensor([0, 1]),
            "edge_ids": torch.tensor([0, 1]),
            "indptr": torch.tensor([0, 1, 2]),
            "indices": torch.tensor([2, 0]),
        }
    )

    assert torch.equal(block.cache["reverse_row"], torch.tensor([1]))
    assert torch.equal(block.cache["reverse_col"], torch.tensor([0]))


def test_coupled_window_scan_materializes_src_and_dst_state() -> None:
    class ToyCoupledCell(torch.nn.Module):
        reads_neighbor_state = True
        state_key = "neighbor_recurrent"

        def __init__(self) -> None:
            super().__init__()
            self.src_history = []
            self.dst_history = []

        def materialize(self, blocks, src):
            block = blocks[-1]
            return {
                "x": src["x"],
                "h_prev": src["h_prev"],
                "state_like": src["h_prev"][: block.num_dst],
            }, block

        def local_forward(self, block, src, dst):
            self.src_history.append(src["h_prev"].detach().clone())
            self.dst_history.append(dst["h_prev"].detach().clone())
            num_dst = int(dst["h_prev"].shape[0])
            return src["x"][:num_dst] + src["h_prev"][:num_dst] + dst["h_prev"]

    graph = sg.graph_block_from_coo(
        src=torch.tensor([0, 1]),
        dst=torch.tensor([0, 1]),
        edge_ids=torch.tensor([0, 1]),
        num_nodes=3,
        format="coo",
    )
    graph.cache["src_state_rows"] = torch.tensor([2, 1, 0])
    graph.cache["dst_state_rows"] = torch.tensor([0, 2])
    graph.src_nodes = torch.tensor([2, 1, 0])
    graph.dst_nodes = torch.tensor([0, 2])
    graph.num_src = 3
    graph.num_dst = 2
    batch = sg.Batch(
        mode="snapshot",
        graph=graph,
        mfgs=((graph,), (graph,)),
        features={"x": (torch.ones(3, 2), torch.full((3, 2), 2.0))},
        state={"neighbor_recurrent": torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])},
        targets={},
    )
    cell = ToyCoupledCell()

    scan = sg.run_coupled_window_scan(
        batch,
        input_project=torch.nn.Identity(),
        cell=cell,
        persist_state=True,
    )

    assert cell.reads_neighbor_state is True
    assert torch.equal(cell.src_history[0], torch.tensor([[3.0, 3.0], [2.0, 2.0], [1.0, 1.0]]))
    assert torch.equal(cell.dst_history[0], torch.tensor([[1.0, 1.0], [3.0, 3.0]]))
    assert torch.equal(cell.src_history[1], torch.tensor([[6.0, 6.0], [2.0, 2.0], [5.0, 5.0]]))
    assert torch.equal(scan.state_embeddings, torch.tensor([[13.0, 13.0], [2.0, 2.0], [10.0, 10.0]]))


def test_coupled_window_scan_uses_hydrated_stale_table_for_every_window() -> None:
    class ToyCoupledCell(torch.nn.Module):
        reads_neighbor_state = True
        state_key = "neighbor_recurrent"

        def __init__(self) -> None:
            super().__init__()
            self.src_history = []
            self.dst_history = []

        def materialize(self, blocks, src):
            return {"x": src["x"], "h_prev": src["h_prev"], "state_like": src["h_prev"]}, blocks[-1]

        def local_forward(self, block, src, dst):
            self.src_history.append(src["h_prev"].detach().clone())
            self.dst_history.append(dst["h_prev"].detach().clone())
            return dst["h_prev"] + 10.0

    block0 = sg.GraphBlock(
        src_nodes=torch.tensor([2, 1, 0]),
        dst_nodes=torch.tensor([0, 2]),
        edge_ids=torch.tensor([0]),
        format="coo",
        row=torch.tensor([0]),
        col=torch.tensor([0]),
        num_src=3,
        num_dst=2,
    )
    block1 = sg.GraphBlock(
        src_nodes=torch.tensor([4, 2, 3]),
        dst_nodes=torch.tensor([3, 4]),
        edge_ids=torch.tensor([1]),
        format="coo",
        row=torch.tensor([0]),
        col=torch.tensor([0]),
        num_src=3,
        num_dst=2,
    )
    batch = sg.Batch(
        mode="snapshot",
        graph=block1,
        mfgs=((block0,), (block1,)),
        features={"x": (torch.zeros(3, 1), torch.zeros(3, 1))},
        state={
            "neighbor_recurrent": torch.tensor([[20.0], [10.0], [30.0], [40.0]]),
            "neighbor_recurrent_node_ids": torch.tensor([2, 1, 3, 4]),
        },
        targets={},
    )
    cell = ToyCoupledCell()

    scan = sg.run_coupled_window_scan(batch, input_project=torch.nn.Identity(), cell=cell, persist_state=True)

    assert torch.equal(cell.src_history[0], torch.tensor([[20.0], [10.0], [0.0]]))
    assert torch.equal(cell.dst_history[0], torch.tensor([[0.0], [20.0]]))
    assert torch.equal(cell.src_history[1], torch.tensor([[40.0], [20.0], [30.0]]))
    assert torch.equal(cell.dst_history[1], torch.tensor([[30.0], [40.0]]))
    assert torch.equal(scan.embeddings, torch.tensor([[40.0], [50.0]]))


def test_coupled_state_materialization_accepts_compact_initial_state() -> None:
    block = sg.GraphBlock(
        src_nodes=torch.tensor([5, 9, 12]),
        dst_nodes=torch.tensor([5, 9]),
        edge_ids=torch.tensor([0]),
        format="coo",
        row=torch.tensor([2]),
        col=torch.tensor([0]),
        num_src=3,
        num_dst=2,
    )
    block.cache["src_state_rows"] = torch.tensor([5, 9, 12])
    block.cache["dst_state_rows"] = torch.tensor([5, 9])
    compact = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    state = sg.materialize_coupled_neighbor_state(
        batch=None,
        blocks=(block,),
        block=block,
        owned_state=compact,
        dst_owned_state=compact,
        state_key="neighbor_recurrent",
        state_reader=None,
    )

    assert torch.equal(state.src_state, compact)
    assert torch.equal(state.dst_state, compact[:2])
    assert torch.equal(state.dst_rows, torch.tensor([5, 9]))


def test_coupled_state_materialization_zero_fills_missing_partial_global_rows() -> None:
    block = sg.GraphBlock(
        src_nodes=torch.tensor([0, 3, 5]),
        dst_nodes=torch.tensor([0, 5]),
        edge_ids=torch.tensor([0]),
        format="coo",
        row=torch.tensor([1]),
        col=torch.tensor([0]),
        num_src=3,
        num_dst=2,
    )
    block.cache["src_state_rows"] = torch.tensor([0, 3, 5])
    block.cache["dst_state_rows"] = torch.tensor([0, 5])
    partial = torch.ones(4, 2)

    state = sg.materialize_coupled_neighbor_state(
        batch=None,
        blocks=(block,),
        block=block,
        owned_state=partial,
        dst_owned_state=partial,
        state_key="neighbor_recurrent",
        state_reader=None,
    )

    assert torch.equal(state.src_state, torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]))
    assert torch.equal(state.dst_state, torch.tensor([[1.0, 1.0], [0.0, 0.0]]))
    assert torch.equal(state.dst_rows, torch.tensor([0, 5]))


def test_coupled_window_scan_can_delay_neighbor_state_only() -> None:
    class ToyDelayedCoupledCell(torch.nn.Module):
        reads_neighbor_state = True
        state_key = "neighbor_recurrent"

        def __init__(self) -> None:
            super().__init__()
            self.src_history = []
            self.dst_history = []

        def materialize(self, blocks, src):
            return {"x": src["x"], "h_prev": src["h_prev"], "state_like": src["h_prev"]}, blocks[-1]

        def local_forward(self, block, src, dst):
            self.src_history.append(src["h_prev"].detach().clone())
            self.dst_history.append(dst["h_prev"].detach().clone())
            num_dst = int(dst["h_prev"].shape[0])
            return dst["h_prev"] + src["h_prev"][:num_dst] + src["x"][:num_dst]

    graph = sg.graph_block_from_coo(
        src=torch.tensor([2, 1]),
        dst=torch.tensor([0, 2]),
        edge_ids=torch.tensor([0, 1]),
        num_nodes=3,
        format="coo",
    )
    graph.cache["src_state_rows"] = torch.tensor([2, 1, 0])
    graph.cache["dst_state_rows"] = torch.tensor([0, 2])
    graph.src_nodes = torch.tensor([2, 1, 0])
    graph.dst_nodes = torch.tensor([0, 2])
    graph.num_src = 3
    graph.num_dst = 2
    batch = sg.Batch(
        mode="snapshot",
        graph=graph,
        mfgs=((graph,), (graph,)),
        features={"x": (torch.ones(3, 1), torch.full((3, 1), 2.0))},
        state={"neighbor_recurrent": torch.tensor([[1.0], [2.0], [3.0]])},
        targets={},
    )
    cell = ToyDelayedCoupledCell()

    scan = sg.run_coupled_window_scan(
        batch,
        input_project=torch.nn.Identity(),
        cell=cell,
        persist_state=True,
        neighbor_state_delay=1,
    )

    assert torch.equal(cell.src_history[0], torch.tensor([[3.0], [2.0], [1.0]]))
    assert torch.equal(cell.dst_history[0], torch.tensor([[1.0], [3.0]]))
    assert torch.equal(cell.src_history[1], torch.tensor([[3.0], [2.0], [1.0]]))
    assert torch.equal(cell.dst_history[1], torch.tensor([[5.0], [6.0]]))
    assert torch.equal(scan.state_embeddings, torch.tensor([[10.0], [2.0], [10.0]]))


def test_coupled_window_scan_can_read_initial_state_from_manager() -> None:
    class ToyCoupledCell(torch.nn.Module):
        reads_neighbor_state = True
        state_key = "neighbor_recurrent"

        def __init__(self) -> None:
            super().__init__()
            self.src_history = []

        def materialize(self, blocks, src):
            return {"x": src["x"], "h_prev": src["h_prev"], "state_like": src["h_prev"]}, blocks[-1]

        def local_forward(self, block, src, dst):
            self.src_history.append(src["h_prev"].detach().clone())
            num_dst = int(dst["h_prev"].shape[0])
            return src["x"][:num_dst] + src["h_prev"][:num_dst] + dst["h_prev"]

    graph = sg.graph_block_from_coo(
        src=torch.tensor([2, 1]),
        dst=torch.tensor([0, 2]),
        edge_ids=torch.tensor([0, 1]),
        num_nodes=3,
        format="coo",
    )
    graph.cache["src_state_rows"] = torch.tensor([2, 1, 0])
    graph.cache["dst_state_rows"] = torch.tensor([0, 2])
    graph.src_nodes = torch.tensor([2, 1, 0])
    graph.dst_nodes = torch.tensor([0, 2])
    graph.num_src = 3
    graph.num_dst = 2
    batch = sg.Batch(
        mode="snapshot",
        graph=graph,
        mfgs=((graph,), (graph,)),
        features={"x": (torch.ones(3, 2), torch.full((3, 2), 2.0))},
        targets={},
    )
    manager = sg.StateManager(
        values=torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
        kind="neighbor_recurrent",
    )
    cell = ToyCoupledCell()

    scan = sg.run_coupled_window_scan(
        batch,
        input_project=torch.nn.Identity(),
        cell=cell,
        state_reader=manager,
    )

    assert torch.equal(cell.src_history[0], torch.tensor([[3.0, 3.0], [2.0, 2.0], [1.0, 1.0]]))
    assert torch.equal(cell.src_history[1], torch.tensor([[3.0, 3.0], [2.0, 2.0], [1.0, 1.0]]))
    assert torch.equal(scan.state_embeddings, torch.tensor([[6.0, 6.0], [2.0, 2.0], [7.0, 7.0]]))


def test_dcrnn_state_update_commits_neighbor_recurrent_timestamp() -> None:
    model = sg.DCRNNModel(in_dim=1, hidden_dim=2, out_dim=1, persist_state=True, num_layers=2)
    target = sg.TaskTarget(
        target_kind="node",
        target_ids=torch.tensor([2, 0]),
        target_ts=torch.tensor([7.0, 7.0]),
        target_owner=torch.zeros(2, dtype=torch.long),
    )
    graph = sg.graph_block_from_coo(
        src=torch.tensor([2, 0]),
        dst=torch.tensor([2, 0]),
        edge_ids=torch.empty(0, dtype=torch.long),
        num_nodes=3,
        format="coo",
    )
    batch = sg.Batch(mode="snapshot", graph=graph, targets={"task": target})
    output = sg.ModelOutput(state_embeddings=torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    delta = model.state_update(batch, output)

    assert delta is not None
    assert delta.kind == "neighbor_recurrent"
    assert torch.equal(delta.node_ids, torch.tensor([2, 0]))
    assert torch.equal(delta.timestamps, torch.tensor([7.0, 7.0]))
    assert delta.metadata["state_scope"] == "neighbor_recurrent"
    assert delta.metadata["state_layers"] == 2


def test_mpnn_lstm_snapshot_batch_forward_backward_and_state_delta() -> None:
    model = sg.MPNNLSTMModel(in_dim=3, hidden_dim=5, out_dim=2)
    batch = _snapshot_batch()
    batch.state = {"node_recurrent": torch.zeros(3, 20)}

    output = model.encode(batch)
    _backward(output)
    delta = model.state_update(batch, output)

    assert output.embeddings.shape == (3, 5)
    assert output.logits is not None
    assert output.logits.shape == (3, 2)
    assert delta is None


def test_mpnn_lstm_persistent_state_is_explicit() -> None:
    model = sg.MPNNLSTMModel(in_dim=3, hidden_dim=5, out_dim=2, persist_state=True)
    batch = _snapshot_batch()
    batch.state = {"node_recurrent": torch.zeros(3, 20)}

    output = model.encode(batch)
    delta = model.state_update(batch, output)

    assert delta is not None
    assert delta.kind == "node_recurrent"
    assert torch.equal(delta.node_ids, torch.tensor([0, 1, 2]))
    assert delta.values.shape == (3, 20)


def test_evolvegcn_uses_dynahb_model_weight_state() -> None:
    model = sg.EvolveGCNModel(in_dim=3, hidden_dim=5, out_dim=2, persist_state=True)
    batch = _snapshot_batch()
    batch.state = {"model_recurrent": torch.zeros(1, 15)}

    output = model.encode(batch)
    _backward(output)
    delta = model.state_update(batch, output)

    assert output.embeddings.shape == (3, 5)
    assert output.logits is not None
    assert output.logits.shape == (3, 2)
    assert output.state_embeddings is not None
    assert output.state_embeddings.shape == (1, 15)
    assert delta is not None
    assert delta.kind == "model_recurrent"
    assert torch.equal(delta.node_ids, torch.tensor([0]))
    assert delta.values.shape == (1, 15)
    assert delta.metadata["state_layout"] == "model_weight"
    assert delta.metadata["weight_shape"] == (3, 5)


def test_evolvegcn_zero_version_uses_learnable_initial_weight() -> None:
    torch.manual_seed(31)
    model = sg.EvolveGCNModel(in_dim=3, hidden_dim=5, out_dim=2, persist_state=True)
    fresh = _snapshot_batch()
    zero_version = _snapshot_batch()
    zero_version.state = {
        "model_recurrent": torch.zeros(1, 15),
        "model_recurrent_version": torch.zeros(1, dtype=torch.long),
    }

    fresh_output = model.encode(fresh)
    zero_output = model.encode(zero_version)

    assert torch.allclose(zero_output.state_embeddings, fresh_output.state_embeddings)


def test_evolvegcn_weight_evolution_depends_on_snapshot_context() -> None:
    torch.manual_seed(37)
    model = sg.EvolveGCNModel(in_dim=3, hidden_dim=5, out_dim=2, persist_state=False)
    first = _snapshot_batch()
    second = _snapshot_batch()
    second.features = {"x": (torch.full((3, 3), 4.0),)}

    first_output = model.encode(first)
    second_output = model.encode(second)

    assert not torch.allclose(first_output.state_embeddings, second_output.state_embeddings)


def test_evolvegcn_log1p_transforms_weight_context_and_spatial_input() -> None:
    torch.manual_seed(41)
    raw_model = sg.EvolveGCNModel(in_dim=3, hidden_dim=5, out_dim=2, input_transform="none")
    log_model = sg.EvolveGCNModel(in_dim=3, hidden_dim=5, out_dim=2, input_transform="log1p")
    log_model.load_state_dict(raw_model.state_dict())
    batch = _snapshot_batch()
    batch.features = {"x": (torch.full((3, 3), 15.0),)}

    raw_output = raw_model.encode(batch)
    log_output = log_model.encode(batch)

    assert not torch.allclose(raw_output.state_embeddings, log_output.state_embeddings)
    assert not torch.allclose(raw_output.embeddings, log_output.embeddings)


def test_dcrnn_snapshot_batch_forward_backward_and_state_delta() -> None:
    model = sg.DCRNNModel(in_dim=3, hidden_dim=5, out_dim=2, diffusion_steps=1)
    batch = _snapshot_batch()

    output = model.encode(batch)
    _backward(output)
    delta = model.state_update(batch, output)

    assert output.embeddings.shape == (3, 5)
    assert output.logits is not None
    assert output.logits.shape == (3, 2)
    assert delta is None


def test_dcrnn_persistent_state_is_explicit() -> None:
    model = sg.DCRNNModel(in_dim=3, hidden_dim=5, out_dim=2, diffusion_steps=1, persist_state=True)
    batch = _snapshot_batch()

    output = model.encode(batch)
    delta = model.state_update(batch, output)

    assert delta is not None
    assert delta.kind == "neighbor_recurrent"
    assert torch.equal(delta.node_ids, torch.tensor([0, 1, 2]))
    assert delta.values.shape == (3, 5)
