"""The main process must never start the CUDA driver: ZeroGPU workers forked from it would then find no GPU."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture
def driver_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: calls.append(1) or False)
    return calls


def bert_forward():
    from transformers import BertConfig, BertModel  # the architecture of bge-small, the embedding model
    model = BertModel(BertConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
                                 vocab_size=10)).eval()
    with torch.no_grad():
        model(input_ids=torch.tensor([[1, 2, 0]]), attention_mask=torch.tensor([[1, 1, 0]]))


def test_a_cpu_forward_pass_does_not_reach_the_cuda_driver(driver_calls):
    from ai_news.llm import keep_cuda_driver_asleep
    keep_cuda_driver_asleep()
    bert_forward()
    assert not driver_calls and torch.cuda.is_current_stream_capturing() is False


def test_the_app_guards_the_driver_before_it_loads_a_model():
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert source.index("\nkeep_cuda_driver_asleep()") < source.index("\nstore = CorpusStore(")
