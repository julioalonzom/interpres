"""Unit tests for interpres text hygiene, provenance guards, leak gate, and scoring."""

from __future__ import annotations

from pathlib import Path
import pytest

from interpres.dataset import BlockPair, check_leaks
from interpres.score import score_block
from interpres.sources import SourceWork
from interpres.text import (
    count_latin_glosses,
    extract_citation_numerals,
    extract_footnotes,
    find_latin_leaks,
    has_loop,
    split_blocks,
    strip_footnotes,
    strip_latin_glosses,
    strip_wiki_links,
    to_plain,
)


def test_strip_wiki_links():
    s = "As Aristotle says in [[III De anima|aristotle-de-anima:liber.iii]] and [[Metaph. IV]]."
    assert strip_wiki_links(s) == "As Aristotle says in III De anima and Metaph. IV."


def test_strip_latin_glosses_preserves_footnotes_and_links():
    s = (
        "Being [*ens*] differs from the act of existing [*esse*]^[1. Cf. *ST* I, q. 3 [ed. Leonina].], "
        "which is grasped by reason [*ratio*] in [this link](https://example.com)."
    )
    cleaned, n = strip_latin_glosses(s)
    assert n == 3
    assert count_latin_glosses(cleaned) == 0
    assert "^[1. Cf. *ST* I, q. 3 [ed. Leonina].]" in cleaned
    assert "[this link](https://example.com)" in cleaned
    assert "Being differs from the act of existing^[1." in cleaned


def test_footnotes_nested_brackets_and_plain():
    s = "First point^[1. See *Metaph.* IV [1003a21].], then *emphatic* **bold**."
    notes = extract_footnotes(s)
    assert notes == ["1. See *Metaph.* IV [1003a21]."]
    assert strip_footnotes(s) == "First point, then *emphatic* **bold**."
    assert to_plain(s) == "First point, then emphatic bold."


def test_find_latin_leaks():
    clean = "The intellect knows being (per se) through its proper object, as Aristotle teaches."
    assert find_latin_leaks(clean) == []

    leaked = (
        "Therefore, sed primum obiectum intellectus nostri naturale est ens in quantum ens, "
        "which proves the conclusion."
    )
    leaks = find_latin_leaks(leaked)
    assert len(leaks) == 1
    assert "intellectus" in leaks[0]


def test_citation_numerals_and_loop():
    s = "As Augustine says in De Trin. lib. 14, c. 8 and 1 Cor. 13:12, cf. q. 2, a. 3."
    nums = extract_citation_numerals(s)
    assert "14" in nums and "8" in nums and "13:12" in nums and "2" in nums and "3" in nums
    assert not has_loop(s)
    assert has_loop("This is a repeated scholastic clause. " * 4)


def test_split_blocks():
    md = "First paragraph.\n\n- Item one\n- Item two\n\nClosing paragraph."
    blocks = split_blocks(md)
    assert len(blocks) == 4
    assert blocks[1] == "- Item one"
    assert blocks[2] == "- Item two"


def test_source_work_validation():
    with pytest.raises(ValueError):
        SourceWork(
            slug="bad-contrib",
            title="Test",
            author="Author",
            century=16,
            genre="commentary",
            tier="contributor_frontier",
            translator="Contributor",
            license="display_permission",
            public_export=True,  # MUST fail!
            split="train",
        ).validate()


def _make_pair(pid: str, work: str, la: str, en: str = "Translated text here for test.") -> BlockPair:
    return BlockPair(
        id=pid,
        work=work,
        author="Author",
        title="Title",
        century=13,
        genre="scotist",
        tier="human_open",
        license="CC0-1.0",
        public_export=True,
        section_slug="sec-1",
        section_title="Sec 1",
        block_idx=0,
        mode="markdown",
        la=la,
        en=en,
        prev_la=None,
        la_words=len(la.split()),
        en_words=len(en.split()),
        footnotes_la=0,
        footnotes_en=0,
        glosses_stripped=0,
    )


def test_leak_gate_blocks_intra_work_overlap_and_exact_dups():
    la = (
        "Quaeritur utrum homini pro statu isto sit necessarium aliquam doctrinam specialem "
        "supernaturaliter inspirari ad quam non posset attingere lumine naturali intellectus."
    )
    train = [_make_pair("t1", "ordinatio", la)]
    test = [_make_pair("e1", "ordinatio", la)]
    with pytest.raises(RuntimeError, match="LEAK GATE FAILED"):
        check_leaks(train, test)

    # Different works quoting an 8-word shared maxim is reported, not fatal
    quote = "Natura non deficit in necessariis nec abundat in superfluis ut dicit Philosophus."
    train2 = [_make_pair("t2", "work-a", f"Ad primum dicendum quod {quote} Et ideo patet.")]
    test2 = [_make_pair("e2", "work-b", f"Secundo arguitur quia {quote} Ergo falsum.")]
    rep = check_leaks(train2, test2)
    assert rep["exact_leaks"] == 0
    assert rep["cross_work_quote_overlaps"] == 1


def test_score_block_gates():
    ref = {
        "id": "w__s__000__md",
        "work": "w",
        "genre": "scotist",
        "tier": "human_open",
        "mode": "markdown",
        "la": "Respondeo dicendum quod Deus est primum ens, ut patet lib. 12, c. 7.^[1. Metaph. XII.]",
        "en": "I answer that God is the first being, as is clear in Book 12, ch. 7.^[1. Metaph. XII.]",
    }
    good = score_block(ref, ref["en"])
    assert good["gate_pass"] is True
    assert good["footnote_parity"] is True
    assert good["gloss_leak"] is False

    glossed = score_block(ref, "I answer that God is the first being [*ens*], as is clear in Book 12, ch. 7.^[1. Metaph. XII.]")
    assert glossed["gloss_leak"] is True
    assert glossed["gate_pass"] is False

    dropped_fn = score_block(ref, "I answer that God is the first being, as is clear in Book 12, ch. 7.")
    assert dropped_fn["footnote_parity"] is False
    assert dropped_fn["gate_pass"] is False

    halluc_ed = score_block(
        ref,
        "I answer that God is the first being, as is clear in Book 12, ch. 7.^[1. Editor's note: Metaph. XII.]",
    )
    assert halluc_ed["editors_note_parity"] is False
    assert halluc_ed["gate_pass"] is False


def test_ordinatio_quirk_normalization():
    from interpres.text import clean_markdown

    la = "Probatio: ((Natura non deficit in necessariis)), ut\ndicit Philosophus."
    en = "Proof: To the second [n.466] it can be\nsaid [*Interpolation*] that nature does not fail."
    assert clean_markdown(la, is_english=False) == 'Probatio: "Natura non deficit in necessariis", ut dicit Philosophus.'
    assert clean_markdown(en, is_english=True) == "Proof: To the second it can be said that nature does not fail."

