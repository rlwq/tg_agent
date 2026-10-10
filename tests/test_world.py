import math

from tgbot.config import Settings
from tgbot.memory.world import HashEmbedder, LocalEmbedder, WorldMemory, bm25_ranking, make_embedder
from tgbot.storage import Store

FACTS = [
    "Вова болеет за Спартак",
    "Тимур болеет за ЦСКА",
    "Игнат встречается с Полиной",
    "Сергей работает программистом в Казани",
    "Полина любит горные лыжи",
]


def make(facts=FACTS, **kw):
    world_memory = WorldMemory(Store(":memory:"), HashEmbedder(), Settings(**kw))
    for t in facts:
        world_memory.add(t)
    return world_memory


def test_hash_embedder_deterministic_and_normalized():
    e = HashEmbedder()
    a, b = e.embed(["Привет, мир", "Привет, мир"])
    assert a == b and len(a) == 256
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-9)
    assert e.embed([""])[0] == [0.0] * 256


def test_make_embedder():
    assert isinstance(make_embedder(Settings(embeddings="hash")), HashEmbedder)
    # локальный создаётся без импорта sentence-transformers
    assert isinstance(make_embedder(Settings(embeddings="local")), LocalEmbedder)


def test_search_empty_memory():
    world_memory = make([])
    assert world_memory.search("кто за кого болеет") == []


def test_search_exact_word_via_bm25():
    world_memory = make()
    # BM25 сам по себе находит факт по точному слову
    texts = [f.text for f, _ in world_memory.store.all_facts()]
    assert bm25_ranking("а в Казани сейчас холодно?", texts) == [3]
    assert bm25_ranking("ничего общего", texts) == []
    # и гибридный поиск ставит его первым
    res = world_memory.search("а в Казани сейчас холодно?", k=1)
    assert [f.text for f in res] == ["Сергей работает программистом в Казани"]


def test_search_respects_k_and_default():
    world_memory = make(search_k=3)
    assert len(world_memory.search("болеет")) == 3
    assert len(world_memory.search("болеет", k=10)) == len(FACTS)
    top2 = {f.text for f in world_memory.search("кто болеет", k=2)}
    assert top2 == {"Вова болеет за Спартак", "Тимур болеет за ЦСКА"}


def test_add_duplicate_warning():
    world_memory = make(duplicate_threshold=0.9)  # у фейковых эмбеддингов шкала своя: порог задаём явно
    fact, dup = world_memory.add("Вова болеет за Спартака")
    assert dup is not None and dup.text == "Вова болеет за Спартак"
    assert fact.id != dup.id
    assert world_memory.get(fact.id).text == "Вова болеет за Спартака"  # добавлен всё равно
    _, dup2 = world_memory.add("Марина печёт торты по выходным")
    assert dup2 is None


def test_upsert_replaces_near_duplicate():
    world_memory = make(duplicate_threshold=0.9)
    fact, old = world_memory.upsert("Вова болеет за Спартака")
    assert old is not None and old.id == "f1" and old.text == "Вова болеет за Спартак"
    assert fact.id == "f1" and fact.text == "Вова болеет за Спартака"
    assert world_memory.get("f1").text == "Вова болеет за Спартака"
    assert len(world_memory.store.all_facts()) == len(FACTS)  # не добавлен, а заменён
    assert world_memory.search("Спартака", k=1)[0].id == "f1"  # эмбеддинг тоже обновлён


def test_upsert_adds_new_fact():
    world_memory = make()
    fact, old = world_memory.upsert("Марина печёт торты по выходным")
    assert old is None and fact.id == f"f{len(FACTS) + 1}"
    assert len(world_memory.store.all_facts()) == len(FACTS) + 1
    fact, old = make([]).upsert("первый факт")
    assert old is None and fact.id == "f1"


def test_upsert_threshold_from_settings():
    world_memory = make(duplicate_threshold=1.01)  # недостижимый порог: всегда новый факт
    _, old = world_memory.upsert("Вова болеет за Спартака")
    assert old is None and len(world_memory.store.all_facts()) == len(FACTS) + 1
    world_memory = make(["Вова болеет за Спартак"], duplicate_threshold=0.0)  # любой факт — дубль
    fact, old = world_memory.upsert("Тимур учится в МГУ")
    assert old.text == "Вова болеет за Спартак" and fact.id == "f1" and fact.text == "Тимур учится в МГУ"


def test_update_delete_get():
    world_memory = make()
    f = world_memory.update("f1", "Вова болеет за Зенит")
    assert f.text == "Вова болеет за Зенит"
    assert world_memory.search("Зенит", k=1)[0].id == "f1"
    assert world_memory.update("f404", "x") is None
    assert world_memory.delete("f1") is True
    assert world_memory.get("f1") is None
    assert world_memory.delete("f1") is False


def test_default_threshold_keeps_similar_but_different_facts():
    # по умолчанию заменяется только почти тот же текст: похожий, но другой факт добавляется рядом
    world_memory = make()
    fact, old = world_memory.upsert("Вова болеет за Спартака")
    assert old is None and fact.id != "f1"
    assert world_memory.get("f1").text == "Вова болеет за Спартак"
    fact, old = world_memory.upsert("Вова болеет за Спартак")  # тот же текст — замена, без дубля
    assert old is not None and old.id == "f1"
