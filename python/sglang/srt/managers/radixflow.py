"""RadixFlow: delay only consumers of checkpoints produced in this pass."""


def _plain_request(req):
    return (
        req.session is None
        and req.multimodal_inputs is None
        and req.input_embeds is None
        and req.positional_embed_overrides is None
        and req.beam_group is None
        and req.dllm_config is None
        and not req.host_hit_length
        and not getattr(req, "shares_history", False)
        and getattr(req, "bidir_prefix_len", -1) < 0
    )


class PendingCheckpoints:
    """Pass-local promises, never cache hits. Native admission still prices all work."""

    def __init__(self, grid, boundary_fn, drop_match, mark_skipped=None):
        self.grid = grid
        self.boundary_fn = boundary_fn
        self.drop_match = drop_match
        self.mark_skipped = mark_skipped
        self._seen = 0
        self._producers = {}

    def defer(self, req, admitted):
        # can_run_list is append-only for a normal admission pass. Do not
        # register a candidate until add_one_req actually admits it.
        for producer in admitted[self._seen :]:
            if (
                not _plain_request(producer)
                or producer.extend_end is None
                or producer.mamba_branching_seqlen is not None
            ):
                continue
            depth = self.boundary_fn(
                producer.prefix_len, producer.extend_len, self.grid
            )
            if depth is None or depth > producer.extend_end or depth % self.grid:
                continue
            namespace = (producer.extra_key, producer.cache_salt)
            self._producers.setdefault(namespace, []).append(
                (depth, producer.full_untruncated_fill_ids)
            )
        self._seen = len(admitted)
        if not _plain_request(req):
            return False
        ids = req.full_untruncated_fill_ids
        limit = req._compute_max_prefix_len(len(ids))
        for depth, tokens in self._producers.get((req.extra_key, req.cache_salt), ()):
            if req.prefix_len < depth <= limit and tokens[:depth] == ids[:depth]:
                self.drop_match(req)
                if self.mark_skipped is not None:
                    self.mark_skipped(req)
                return True
        return False
