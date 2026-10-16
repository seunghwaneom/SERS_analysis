import gc
import weakref

from sers_panel.state import SessionState


def test_closed_owned_state_is_garbage_collectable():
    state = SessionState()
    state_ref = weakref.ref(state)
    state.close()
    del state
    gc.collect()

    assert state_ref() is None
