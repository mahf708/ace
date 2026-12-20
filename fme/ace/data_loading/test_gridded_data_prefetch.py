import pytest

from fme.ace.data_loading.gridded_data import _ThreadPrefetch


def test_thread_prefetch_yields_all_items_in_order():
    items = list(range(7))
    wrapped = _ThreadPrefetch(items)
    assert len(wrapped) == 7
    assert list(wrapped) == items
    assert list(wrapped) == items  # can be iterated again


def test_thread_prefetch_reraises_loader_errors():
    def gen():
        yield 1
        raise RuntimeError("boom")

    class Loader:
        def __len__(self):
            return 2

        def __iter__(self):
            return gen()

    it = iter(_ThreadPrefetch(Loader()))
    assert next(it) == 1
    with pytest.raises(RuntimeError, match="boom"):
        next(it)
