from contextlib import contextmanager


class ElasticModuleMixin:
    """Inference-compatible elastic memory mixin for native Jittor modules."""

    def _get_input_size(self, *args, **kwargs):
        return 0

    @contextmanager
    def with_mem_ratio(self, mem_ratio=1.0):
        yield mem_ratio
