from clipmaker.segment import Candidate, Sentence, candidate_clips, select_clips, split_sentences


def _seg(start, end, words):
    step = (end - start) / len(words)
    return {"start": start, "end": end, "text": " ".join(words),
            "words": [{"start": start + i * step, "end": start + (i + 1) * step, "word": w} for i, w in enumerate(words)]}


def test_split_on_punctuation_and_pause():
    segs = [
        _seg(0, 2, ["Hello", "there."]),
        _seg(2.1, 4, ["How", "are", "you?", "Fine"]),
        _seg(5.0, 6, ["thanks"]),  # 1 s pause before -> new sentence even without punctuation
    ]
    sents = split_sentences(segs)
    assert [s.text for s in sents] == ["Hello there.", "How are you?", "Fine", "thanks"]
    assert sents[1].start == 2.1 and sents[3].end == 6


def test_split_hebrew_punctuation():
    sents = split_sentences([_seg(0, 3, ["שלום", "לכולם.", "מה", "נשמע?"])])
    assert [s.text for s in sents] == ["שלום לכולם.", "מה נשמע?"]


def _sentences(n, dur=8.0, gap=0.5):
    return [Sentence(i * (dur + gap), i * (dur + gap) + dur, f"s{i}.") for i in range(n)]


def test_candidates_respect_length_limits():
    cands = candidate_clips(_sentences(12))
    assert cands
    assert all(15 <= c.duration <= 60 for c in cands)


def test_short_talk_gives_single_full_candidate():
    cands = candidate_clips(_sentences(1, dur=10))
    assert len(cands) == 1 and cands[0].start == 0 and cands[0].end == 10


def test_select_clips_no_overlap_and_ordered():
    chosen = select_clips(candidate_clips(_sentences(12)), max_clips=3, min_score=0.0)
    assert 1 <= len(chosen) <= 3
    for a, b in zip(chosen, chosen[1:]):
        assert a.last < b.first and a.start < b.start


def test_candidates_prefer_edges_in_pauses():
    # s1 and s2 touch (no pause): a clip may not start at s2 or end at s1
    sents = [Sentence(0, 8, "a."), Sentence(8.5, 16, "b."), Sentence(16, 24, "c."), Sentence(24.5, 32, "d.")]
    cands = candidate_clips(sents)
    assert cands
    assert all(c.first != 2 and c.last != 1 for c in cands)


def _c(first, last, score):
    return Candidate(first * 10.0, last * 10.0 + 9, first, last, "", score)


def test_select_prefers_two_good_over_one_long():
    cands = [_c(0, 5, 0.95), _c(0, 2, 0.9), _c(3, 5, 0.9)]
    chosen = select_clips(cands, max_clips=5)
    assert [(c.first, c.last) for c in chosen] == [(0, 2), (3, 5)]


def test_select_drops_weak_but_never_returns_empty():
    cands = [_c(0, 2, 0.9), _c(3, 5, 0.5)]
    assert [(c.first, c.last) for c in select_clips(cands)] == [(0, 2)]
    assert [(c.first, c.last) for c in select_clips([_c(0, 2, 0.3), _c(3, 5, 0.4)])] == [(3, 5)]
    assert len(select_clips(cands, max_clips=1)) == 1


def test_auto_max_clips_grows_with_length(monkeypatch):
    from clipmaker.segment import auto_max_clips

    monkeypatch.delenv("CLIPMAKER_MAX_CLIPS", raising=False)
    assert auto_max_clips(0) == 5
    assert auto_max_clips(10 * 60) == 5
    assert auto_max_clips(30 * 60) == 5
    assert auto_max_clips(44 * 60) == 5
    assert auto_max_clips(45 * 60) == 6
    assert auto_max_clips(60 * 60) == 7
    assert auto_max_clips(2 * 3600) == 11
    assert auto_max_clips(4 * 3600) == 15
    assert auto_max_clips(10 * 3600) == 15


def test_auto_max_clips_env_override(monkeypatch):
    from clipmaker.segment import auto_max_clips

    monkeypatch.setenv("CLIPMAKER_MAX_CLIPS", "9")
    assert auto_max_clips(60) == 9
    monkeypatch.setenv("CLIPMAKER_MAX_CLIPS", "nope")
    assert auto_max_clips(60) == 5
    monkeypatch.setenv("CLIPMAKER_MAX_CLIPS", "0")
    assert auto_max_clips(2 * 3600) == 11
