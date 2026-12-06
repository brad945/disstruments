import numpy as np

from disstruments.ml.datasets.base import Record
from disstruments.ml.eval.harness import EvalArrays, label_items, label_matrices
from disstruments.ml.eval.triangle import arm_of, node_list, subset_map
from disstruments.ml.taxonomy import get_taxonomy


def test_node_lists_partition_the_openmic_classes():
    tax = get_taxonomy()
    t9, u11 = node_list("trained9", tax), node_list("untrained11", tax)
    assert len(t9) == 9 and len(u11) == 11 and not set(t9) & set(u11)
    assert {"guitar", "keys.piano", "drums", "bass"} <= set(t9)   # the M3 trained-9


def test_arm_names_split_seed():
    assert arm_of("c3_cnn_n254_s2") == ("c3_cnn_n254", 2)
    assert arm_of("c1_mert_s0") == ("c1_mert", 0)
    assert arm_of("reference") == ("reference", None)


def test_trained9_drops_nodes_the_test_set_cannot_score():
    """Golden-1: every song has drums, so `drums` has no negatives and no AP. With arrays the
    list is cut to scoreable nodes and the subset mean stays finite; without arrays (the
    plan's fixed definition) it is still the full nine."""
    tax = get_taxonomy()
    recs = []
    for i in range(8):
        present = ["drums.acoustic_kit"] + (["guitar.electric.clean"] if i % 2 else ["keys.piano"])
        recs.append(Record(dataset="golden", item_id=f"s{i}", split="test", artist=f"a{i}",
                           positive=frozenset(tax.close_upward(present)), source_labels=(),
                           observed=frozenset(tax.nodes)))
    ids, y, m = label_matrices(label_items(recs), tax)
    rng = np.random.default_rng(0)
    a = EvalArrays(ids, list(tax.nodes), y, m, rng.random((len(ids), len(tax.nodes))), 0.5, 15,
                   [f"artist:{r.artist}" for r in recs])
    full, cut = node_list("trained9", tax), node_list("trained9", tax, a)
    assert "drums" in full and "drums" not in cut
    assert set(cut) == {"guitar", "keys.piano"}        # 4 positives and 4 negatives each
    assert np.isfinite(subset_map(a, tax, cut))
