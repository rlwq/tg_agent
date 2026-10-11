"""Зрение: агент, пометка фото в тексте сообщения, приём фото из Telegram."""

from datetime import UTC, datetime
from types import SimpleNamespace

from tgbot import prompts
from tgbot.agents.vision import PHOTO, SCHEMA, described, run_vision
from tgbot.models import Message
from tgbot.telegram import forwarded_from, message_text, to_message
from tests.fakes import FakeLLM

T0 = datetime(2026, 10, 9, 16, 10, tzinfo=UTC)
MSGS = [
    Message("1", "Глеб", "кто что ест?", T0),
    Message("2", "Игнат", "[фото] мой обед", T0, reply_to="1", photo="file-2"),
    Message("3", "Глеб", "жесть", T0),
]


def test_described_keeps_caption():
    assert described("[фото]", "тарелка пельменей") == "[фото: тарелка пельменей]"
    assert described("[фото] мой обед", "тарелка пельменей") == "[фото: тарелка пельменей] мой обед"


async def test_run_vision_sends_image_and_context():
    llm = FakeLLM({"vision": [{"description": "  тарелка пельменей\nсо [сметаной]  "}]})
    text, call = await run_vision(llm, "haiku", b"JPEG", MSGS[1], "9 окт 15:00 — Спорили про еду.", MSGS)
    assert text == "тарелка пельменей со (сметаной)"  # одна строка, скобки пометки не ломаются
    c = llm.calls[0]
    assert c["step"] == call.step == "vision" and c["images"] == [b"JPEG"]
    assert c["system"] == prompts.text("vision", "system") and c["schema"] == SCHEMA
    assert c["prompt"].splitlines() == [
        "Память о чате:",
        "9 окт 15:00 — Спорили про еду.",
        "",
        "Текущий разговор (строка с «|» над сообщением — то, на что оно отвечает):",
        "16:10 Глеб: кто что ест?",
        "16:10 Глеб: жесть",
        "",
        "Сообщение с фото:",
        "| Глеб: кто что ест?",
        "16:10 Игнат: [фото] мой обед",
    ]


async def test_run_vision_empty_description():
    llm = FakeLLM({"vision": [{"description": "  "}]})
    assert (await run_vision(llm, "haiku", b"JPEG", MSGS[1], "", MSGS))[0] == ""
    assert "Память о чате:\n(пусто)" in llm.calls[0]["prompt"]


def tg(**kw):
    base = dict(message_id=7, text=None, caption=None, photo=None, sticker=None, video=None, voice=None,
                video_note=None, animation=None, document=None, poll=None, date=T0, reply_to_message=None,
                from_user=SimpleNamespace(id=5, full_name="Игнат", username="Ignat"), sender_chat=None,
                forward_origin=None)
    return SimpleNamespace(**{**base, **kw})


def test_photo_from_telegram_is_marked_and_remembered():
    sizes = [SimpleNamespace(file_id="small"), SimpleNamespace(file_id="big")]
    assert message_text(tg(photo=sizes)) == PHOTO
    assert message_text(tg(photo=sizes, caption="мой обед")) == "[фото] мой обед"
    m = to_message(tg(photo=sizes, caption="мой обед"), bot_id=1)
    assert m.photo == "big" and m.text == "[фото] мой обед"  # берём самый крупный размер
    assert to_message(tg(text="привет"), bot_id=1).photo is None


def test_forwarded_from_telegram():
    user = SimpleNamespace(id=9, full_name="Gleb O", username="Gleb_O")
    assert forwarded_from(tg(), bot_id=1) is None
    by_user = tg(text="смотрите", forward_origin=SimpleNamespace(sender_user=user))
    assert forwarded_from(by_user, bot_id=1) == "Gleb O"
    assert forwarded_from(by_user, bot_id=1, names={"gleb_o": "Глеб"}) == "Глеб"  # имя из /name по нику
    assert forwarded_from(by_user, bot_id=9) == "Бот"  # переслали сообщение самого бота
    hidden = tg(forward_origin=SimpleNamespace(sender_user_name="Скрытый Вася"))
    channel = tg(forward_origin=SimpleNamespace(chat=SimpleNamespace(title="Новости НГУ")))
    group = tg(forward_origin=SimpleNamespace(sender_chat=SimpleNamespace(title="Чат потока")))
    assert [forwarded_from(x, bot_id=1) for x in (hidden, channel, group)] == ["Скрытый Вася", "Новости НГУ", "Чат потока"]
    assert to_message(by_user, bot_id=1, names={"gleb_o": "Глеб"}).forwarded_from == "Глеб"
