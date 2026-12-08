"""``get_available_memory`` stays importable: the continuous-integration scripts of the infrastructure repository
call it as a preflight check of each test environment."""
from brainscore_core.memory import get_available_memory


def test_the_available_memory_is_a_positive_number_of_bytes():
    available = get_available_memory()
    assert isinstance(available, int) and available > 0
