"""Nonblocking confidence history for pinned bf151b7eb; no CUDA import at load."""
from contextlib import contextmanager
from functools import wraps
from types import SimpleNamespace

import numpy as np


class ConfidenceRing:
    """CPU cache never aliases pinned memory written by an outstanding D2H."""
    def __init__(self, buffers, events):
        self.buffers, self.events = buffers, events
        self.cache = np.ones_like(buffers[0].np)
        self.generation = np.zeros(self.cache.shape[0], dtype=np.int64)
        self.pending = [None] * len(buffers)
        self.sequence = 0
        self.published = np.full(self.cache.shape[0], -1, dtype=np.int64)
        self.owners = {}

    def reset(self, slot):
        self.generation[slot] += 1
        self.cache[slot] = 1.0
        self.published[slot] = -1

    def reconcile(self, mapping):
        owners = {slot: rid for rid, slot in mapping.items()}
        for slot, rid in owners.items():
            if self.owners.get(slot) != rid:
                self.reset(slot)
        self.owners = owners

    def poll(self):
        for i, pending in enumerate(self.pending):
            if pending is None or not self.events[i].query():
                continue
            sequence, generation = pending
            valid = (generation == self.generation) & (sequence > self.published)
            self.cache[valid] = self.buffers[i].np[valid]
            self.published[valid] = sequence
            self.pending[i] = None

    def free_slot(self):
        return next((i for i, p in enumerate(self.pending) if p is None), None)

    def issued(self, i):
        self.sequence += 1
        self.pending[i] = (self.sequence, self.generation.copy())


@contextmanager
def stable_view(av, ring):
    """Both native stock and D-Cut budget readers keep their exact interface."""
    buffers, idx = av._stale_confidences, av._stale_idx
    av._stale_confidences, av._stale_idx = [SimpleNamespace(np=ring.cache)], 0
    try:
        yield
    finally:
        av._stale_confidences, av._stale_idx = buffers, idx


def install_async_confidence(av_cls=None):
    if av_cls is None:
        from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager as av_cls
    if getattr(av_cls, '_flashspec_r3_confidence', False):
        return False
    record, get, add = av_cls.record_confidences, av_cls.get_num_tokens, av_cls.add_request

    def state(av):
        if not hasattr(av, '_flashspec_conf_ring'):
            av._flashspec_conf_ring = ConfidenceRing(av._stale_confidences, av._copy_events)
        return av._flashspec_conf_ring

    @wraps(add)
    def add_request(av, req_idx):
        ring = state(av)
        ring.reset(req_idx)
        # Native add_request resets the GPU row and the stable CPU view, never
        # pinned rows still owned by DMA. Keep the optimizer's scorer reset hook.
        resets = av._pending_resets
        av._pending_resets = [[]]
        try:
            with stable_view(av, ring):
                return add(av, req_idx)
        finally:
            av._pending_resets = resets

    @wraps(get)
    def get_num_tokens(av, *args, **kwargs):
        ring = state(av)
        ring.reconcile(av.req_states.req_id_to_index)
        ring.poll()
        with stable_view(av, ring):
            return get(av, *args, **kwargs)

    @wraps(record)
    def record_confidences(av, confidence, batch):
        import torch
        from vllm.v1.worker.gpu.async_utils import stream
        ring = state(av)
        ring.reconcile(av.req_states.req_id_to_index)
        ring.poll()
        # Ranking always sees this step, even when all D2H slots are busy.
        av._confidence_probs[batch.idx_mapping] = confidence[:batch.num_reqs]
        i = ring.free_slot()
        if i is None:
            return
        slot = ring.buffers[i]
        slot.gpu.copy_(av._confidence_probs)
        current = torch.accelerator.current_stream(av.req_states.device)
        av._copy_stream.wait_stream(current)
        with stream(av._copy_stream, current):
            slot.copy_to_cpu()
            ring.events[i].record()
        ring.issued(i)

    av_cls.add_request = add_request
    av_cls.get_num_tokens = get_num_tokens
    av_cls.record_confidences = record_confidences
    av_cls._flashspec_r3_confidence = True
    return True
