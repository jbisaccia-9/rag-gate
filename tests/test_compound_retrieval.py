import pytest

from raggate.agent import ScriptedModel, grounding_gate, run_agent
from raggate.embed import HashEmbedder
from raggate.index import Index


@pytest.fixture
def index():
    idx = Index(HashEmbedder())
    # Each long clause matches both an instruction and a nearby maintenance note.
    # The short clause asks for a separate fact needed to carry out the instruction.
    docs = {
        "kiln-tray": "The cobalt ceramic kiln sample cooling tray is the copper tray.",
        "kiln-log": "The cobalt ceramic kiln sample cooling log records cracks after firing.",
        "dispatch": "Dispatch is at noon, when the courier collects the loaded trays.",
        "marsh-sleeve": "The tidal marsh salinity survey probe sleeve is the violet sleeve.",
        "marsh-log": "The tidal marsh salinity survey probe log records corrosion after use.",
        "handoff": "Handoff is at Elm Pier, beside the eastern boathouse steps.",
    }
    for doc_id, text in docs.items():
        idx.add_document(doc_id, text)
    return idx


@pytest.mark.parametrize("question, instruction, logistics", [
    pytest.param("Which tray is for cobalt ceramic kiln sample cooling and when is dispatch?",
                 "kiln-tray#0", "dispatch#0", id="pack-tray-for-dispatch"),
    pytest.param("Which sleeve is for the tidal marsh salinity survey probe and where is handoff?",
                 "marsh-sleeve#0", "handoff#0", id="prepare-probe-for-handoff"),
])
def test_compound_evidence_and_grounding(index, question, instruction, logistics):
    # ScriptedModel issues one k=2 search for each clause.
    single = {cid for _, cid, _ in index.search_ids(question, k=2)}
    assert instruction in single
    assert logistics not in single

    answer, retrieved = run_agent(ScriptedModel(), index, question)
    assert len(retrieved) == 4
    assert instruction in retrieved[:2]
    assert logistics not in retrieved[:2]
    assert logistics in retrieved[2:]
    for cid in (instruction, logistics):
        assert f"[{cid}]" in answer
    assert grounding_gate(answer, retrieved) == 0

    # Change only the citation evidence, keeping the same question and retrieval trace.
    unseen = next(cid for _, _, cid, _ in index.rows if cid not in retrieved)
    assert grounding_gate(f"{answer}\nAdditional source [{unseen}]", retrieved) == 1
