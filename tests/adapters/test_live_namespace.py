"""Run namespace (DV_RUN_NS): isolated benchmark cells in one set of datapacks. No network."""

# ruff: noqa: F811  (the imported `server` fixture is also a parameter name)
import pytest

from tests.adapters.test_live_store import Server, make, obs, server, session  # noqa: F401


def write(store, sid, oid):
    with store:
        store.save_conversation(session(sid), "decoy_01")
        store.add_private(obs(oid), "decoy_01")
        store.write_trace(f"t-{oid}", "decoy_01", {"action": "x"})


def seen(store):
    return (
        [s.session_id for s in store.list_conversations()],
        [o.obs_id for o in store.list_observations()],
        [t.trace_id for t in store.list_traces()],
    )


def under(monkeypatch, server, ns):
    if ns is None:
        monkeypatch.delenv("DV_RUN_NS", raising=False)
    else:
        monkeypatch.setenv("DV_RUN_NS", ns)
    return make(server)


def test_namespaces_are_isolated_from_each_other_and_from_none(server, monkeypatch):
    write(under(monkeypatch, server, None), "s0", "o0")
    write(under(monkeypatch, server, "a"), "s1", "o1")
    assert seen(under(monkeypatch, server, "a")) == (["s1"], ["o1"], ["t-o1"])
    assert seen(under(monkeypatch, server, "b")) == ([], [], [])
    assert under(monkeypatch, server, "b").get_conversation("s1") is None
    assert seen(under(monkeypatch, server, None)) == (["s0"], ["o0"], ["t-o0"])
    assert under(monkeypatch, server, None).get_conversation("s1") is None

    # the same ids can be written again in another namespace
    write(under(monkeypatch, server, "b"), "s1", "o1")
    assert seen(under(monkeypatch, server, "b")) == (["s1"], ["o1"], ["t-o1"])
    assert seen(under(monkeypatch, server, "a")) == (["s1"], ["o1"], ["t-o1"])
    assert seen(under(monkeypatch, server, None)) == (["s0"], ["o0"], ["t-o0"])


@pytest.mark.parametrize(("reader", "own"), [(None, "s0"), ("a", "s1"), ("b", None)])
def test_other_namespaces_turns_are_never_read(server, monkeypatch, reader, own):
    write(under(monkeypatch, server, None), "s0", "o0")
    write(under(monkeypatch, server, "a"), "s1", "o1")
    read, real = [], server.conversation_get

    def spy(conversation_id, **args):
        read.append(conversation_id)
        return real(conversation_id, **args)

    monkeypatch.setattr(server, "conversation_get", spy)
    found = [s.session_id for s in under(monkeypatch, server, reader).list_conversations()]
    assert found == ([own] if own else [])
    titles = {c["id"]: c["title"] for c in server.conversations.values()}
    expected = {None: "dv-session s0", "a": "dv-session@a s1"}.get(reader)
    assert [titles[i] for i in read] == ([expected] if expected else [])


@pytest.mark.parametrize("none", [None, ""], ids=["unset", "blank"])
def test_unset_writes_the_same_bytes_and_reads_unnamespaced_rows(server, monkeypatch, none):
    monkeypatch.setattr("time.time_ns", lambda: 1000)
    store = under(monkeypatch, server, none)
    with store:
        store.save_conversation(session(), "decoy_01")
        store.set_marker("s1", "traced", "tracer")

    (conversation,) = [c for k, c in server.conversations.items() if k.startswith("dv-sess-s1@")]
    assert [m["output"] for m in conversation["messages"].values()] == [
        'dv-json {"dv_session":1,"seq":1000,"session":{"schema_version":1,"session_id":"s1",'
        '"family_hint":"fam_x","decoy_id":"decoy_01","response_class":"rc_comply",'
        '"propensity":0.5,"turns":[{"speaker":"scammer","text":"pay now","lang":"en",'
        '"moves":{}}],"ended":"timeout","source":"simulated","scammer_id":"scam_1",'
        '"assign_id":"a1"}}'
    ]
    assert [text for _, _, text in server.memories] == [
        '{"dv_table":"marker","schema_version":1,"rows":[{"seq":1001,"op":"marker",'
        '"k":["s1","traced"],"a":["s1","traced"],"by":"tracer"}]}'
    ]
    write(under(monkeypatch, server, "a"), "s2", "o2")
    assert seen(under(monkeypatch, server, none)) == (["s1"], [], [])


@pytest.mark.parametrize("bad", [" ", "A", "a b", "a.b", "a\n", "x" * 33])
def test_a_bad_namespace_is_refused(server, monkeypatch, bad):
    monkeypatch.setenv("DV_RUN_NS", bad)
    with pytest.raises(ValueError, match="DV_RUN_NS"):
        make(server)


def test_metered_calls_are_names_the_call_counter_uses(server):
    store = make(server)
    write(store, "s1", "o1")
    assert set(store.metered_calls) == {"turns", "memory_adds"}
    assert set(store.metered_calls.values()) <= set(store.call_counts())
