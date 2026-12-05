"""Strict GPU gate. No runtime provisioning; run only on an authorized SM120 host.

The reference is the pinned wheel's snapshot kernel, never the JIT's snapshot.
All comparisons use integer views (including signed zero / NaN payloads).
Receipts are atomic, source-bound, and removed before every attempt.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
from . import round7_recoverssm as r7


def bitwise(actual, expected, label):
    import torch
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(label + ': shape/dtype mismatch')
    kind = torch.int32 if actual.element_size() == 4 else torch.int16
    if not torch.equal(actual.contiguous().view(kind), expected.contiguous().view(kind)):
        raise AssertionError(label + ': bitwise mismatch (fail closed)')


def case_layout(batch, positions, padding):
    lengths = [1 + (i % positions) for i in range(batch)]
    lengths[0] = positions
    ids = list(range(1, batch + 1))
    if padding:
        lengths += [0, positions]
        ids += [0, 0]
    return lengths, ids


def run_case(batch, positions, accepted, graph=False, rounds=3, padding=True):
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import GDNRecoverSSMCommitContext
    torch.manual_seed(713 + batch + positions)
    # Optional null and zero-length rows; padding=False exercises true c1/SplitV4.
    lengths, slots = case_layout(batch, positions, padding)
    n = len(lengths)
    cu = torch.tensor([0] + list(__import__('itertools').accumulate(lengths)), device='cuda', dtype=torch.int32)
    ids = torch.tensor(slots, device='cuda', dtype=torch.int32)[:, None]
    snapshot_ids = torch.zeros(n, positions, dtype=torch.int32, device='cuda')
    for i in range(batch):
        snapshot_ids[i] = torch.arange(1+i*positions, 1+(i+1)*positions, device='cuda', dtype=torch.int32)
    initial = torch.randn(batch+1, 48, 128, 128, device='cuda', dtype=torch.float32) * .05
    base = initial.clone()
    old = torch.zeros(1+batch*positions, 48, 128, 128, device='cuda', dtype=torch.float32)
    replay = torch.full((batch+1, 48, positions, 257), float('nan'), device='cuda')
    untouched_null = replay[0].clone()
    conv = torch.randn(batch+1, 10240, positions+2, device='cuda', dtype=torch.bfloat16)
    conv_initial = conv.clone()
    old_conv = conv.clone()
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    conv_weights = torch.randn(10240, 4, device='cuda', dtype=torch.bfloat16) * .05
    ctx = GDNRecoverSSMCommitContext.from_tensors([conv], [base], [replay],
               spec_query_len=positions, max_num_reqs=n)
    total = sum(lengths)
    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)
    x, a, b = rand(total, 10240), rand(total, 48), rand(total, 48)
    gate = rand(total, 48, 128)
    A = torch.randn(48, device='cuda', dtype=torch.float32)
    bias, weight = rand(48), rand(128)
    output, reference = torch.zeros_like(gate), torch.zeros_like(gate)
    ones = torch.ones(n, dtype=torch.int32, device='cuda')
    counts = torch.tensor([min(accepted, t) for t in lengths], device='cuda', dtype=torch.int32)
    verify = r7.register_op()
    def new_verify():
        verify(x, a, b, A, bias, ids, cu, base, replay, gate, weight, output,
               128**-.5, 1e-6, 'sigmoid')
    def commit():
        ctx.commit(counts, ids[:, 0], cu)
    def old_verify():
        ops.fused_gdn_decode_post_conv_mtp(
            mixed_qkv=x, a=a, b=b, A_log=A, dt_bias=bias, state_indices=snapshot_ids,
            cu_seqlens=cu, num_accepted_tokens=ones, state=old,
            output_gate=gate, norm_weight=weight, out=reference,
            scale=128**-.5, norm_eps=1e-6, output_gate_activation='sigmoid')
    # Warm all kernels before capture; never compile inside a graph.
    new_verify(); commit()
    base.copy_(initial); conv.copy_(conv_initial)
    if graph and batch == 1 and positions == 8:
        # Exercise custom_op fake registration / functionalization, not just
        # raw CUDA graph capture of a Python callable.
        compiled = torch.compile(new_verify, fullgraph=True)
        new_verify()
        eager = output.clone()
        compiled()
        bitwise(output, eager, 'torch.compile/fullgraph output')
        bitwise(base, initial, 'torch.compile modified checkpoint')
    graphs = None
    if graph:
        gv, gc = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(gv):
            new_verify()
        with torch.cuda.graph(gc):
            commit()
        graphs = gv, gc
        base.copy_(initial); conv.copy_(conv_initial)
    previous_counts = ones.clone()
    for step in range(rounds):
        before = base.clone()
        # Same physical slot reused each step, after commit, with fresh inputs.
        raw = rand(total, 10240)
        old_x = causal_conv1d_update(raw.clone(), old_conv, conv_weights, None, 'silu',
            conv_state_indices=ids[:, 0], num_accepted_tokens=previous_counts,
            query_start_loc=cu, max_query_len=positions, validate_data=False)
        new_x = causal_conv1d_update(raw.clone(), conv, conv_weights, None, 'silu',
            conv_state_indices=ids[:, 0], num_accepted_tokens=ones,
            query_start_loc=cu, max_query_len=positions, validate_data=False)
        bitwise(new_x, old_x, 'conv accepted-offset vs compacted checkpoint')
        x.copy_(new_x)
        conv_before_commit = conv.clone()
        for i in range(batch):
            old[1+i*positions].copy_(base[1+i])
        old_verify()
        (graphs[0].replay if graphs else new_verify)()
        bitwise(output, reference, f'outputs step={step} graph={graph}')
        bitwise(base, before, 'verify modified checkpoint')
        bitwise(replay[0], untouched_null, 'null records changed')
        # Graph/eager direct comparison using precisely the same checkpoint.
        if graph:
            eager_output = output.clone()
            new_verify()
            bitwise(output, eager_output, 'graph/eager output')
        (graphs[1].replay if graphs else commit)()
        for i, length in enumerate(lengths[:batch]):
            take = min(accepted, length)
            bitwise(base[i+1], old[1+i*positions+take-1], 'committed prefix incl anchor')
            bitwise(conv[i+1, :, :3], conv_before_commit[i+1, :, take-1:take+2], 'accepted conv window')
        bitwise(base[0], initial[0], 'null checkpoint changed')
        previous_counts.copy_(counts.clamp_min(1))
    return dict(batch=batch, request_rows=n, padding=padding, positions=positions,
                accepted=accepted, graph=graph, steps=rounds)


def timing():
    """c16, six groups of six layers, includes prepare plan + fold + conv compact."""
    import torch
    from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import GDNRecoverSSMCommitContext
    verify = r7.register_op()
    n, p, slots = 16, 8, 17
    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device='cuda', dtype=dtype)
    states = [rand(slots,48,128,128,dtype=torch.float32) for _ in range(36)]
    recs = [torch.empty(slots,48,p,257,device='cuda') for _ in range(36)]
    convs = [rand(slots,10240,10) for _ in range(36)]
    contexts = [GDNRecoverSSMCommitContext.from_tensors(convs[i:i+6], states[i:i+6], recs[i:i+6],
                spec_query_len=p,max_num_reqs=n) for i in range(0,36,6)]
    x,a,b,gate = rand(n*p,10240),rand(n*p,48),rand(n*p,48),rand(n*p,48,128)
    A, bias, weight = rand(48,dtype=torch.float32),rand(48),rand(128)
    ids=torch.arange(1,slots,device='cuda',dtype=torch.int32)[:,None]
    cu=torch.arange(0,n*p+1,p,device='cuda',dtype=torch.int32)
    counts=torch.full((n,),3,device='cuda',dtype=torch.int32)
    out=torch.empty_like(gate)
    def step():
        for s,r in zip(states,recs):
            verify(x,a,b,A,bias,ids,cu,s,r,gate,weight,out,128**-.5,1e-6,'sigmoid')
        for ctx in contexts:
            ctx.commit(counts,ids[:,0],cu)
    step()
    isolated_states = [s.clone() for s in states]
    isolated_convs = [c.clone() for c in convs]
    # Verify fresh records, then commit grouped and individual from identical bases.
    for s,r in zip(states,recs):
        verify(x,a,b,A,bias,ids,cu,s,r,gate,weight,out,128**-.5,1e-6,'sigmoid')
    for ctx in contexts:ctx.commit(counts,ids[:,0],cu)
    for i in range(36):
        single=GDNRecoverSSMCommitContext.from_tensors([isolated_convs[i]], [isolated_states[i]], [recs[i]],
                       spec_query_len=p,max_num_reqs=n)
        single.commit(counts,ids[:,0],cu)
        bitwise(states[i],isolated_states[i],f'grouped layer={i}')
        bitwise(convs[i],isolated_convs[i],f'grouped conv layer={i}')
    del isolated_states, isolated_convs, single
    for _ in range(3):step()
    samples=[]
    for _ in range(20):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();step();end.record();end.synchronize()
        samples.append(start.elapsed_time(end))
    return dict(c=16,groups=6,layers_per_group=6,query_len=8,accepted_including_anchor=3,
                verify_prepare_fold_compact_p50_ms=statistics.median(samples),samples_ms=samples,
                records_bytes=sum(r.numel()*4 for r in recs),
                peak_bytes=torch.cuda.max_memory_allocated(),
                scope='post-conv verify + grouped commit; serving step includes conv update separately')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--jit-only',action='store_true')
    args=parser.parse_args()
    args.receipt.unlink(missing_ok=True)
    import torch, vllm
    if r7.PIN not in vllm.__version__:raise RuntimeError('wrong reference wheel')
    r7.register_op();r7.upstream_modules()
    if args.jit_only:return
    cases=[]
    for positions in range(1,9):
        for accepted in range(1,positions+1):
            for graph in (False,True):
                cases.append(run_case(3,positions,accepted,graph))
    # Exercise SplitV heuristic around small/large CTA counts.
    for batch in (1,4,16):
        cases.append(run_case(batch,8,8,True))
    for accepted in range(1,9):
        for graph in (False, True):
            cases.append(run_case(1,8,accepted,graph,padding=False))
    result=dict(passed=True,source_digest=r7.source_digest(),upstream=r7.UPSTREAM,
                reference=vllm.__version__,torch=torch.__version__,cases=cases,timing=timing(),
                serving_lifecycle='Gate0 still required: mixed prefill, FULL dispatch, pool/group topology')
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.receipt.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(args.receipt)


if __name__=='__main__':main()
