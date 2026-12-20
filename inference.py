import argparse
import csv
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODELS = {
    "qwen": ROOT / "models" / "qwen3-0.6b",
    "rut5": ROOT / "models" / "rut5-small",
}


MARKER = "<extra_id_0>"

TAG_RE = re.compile(r"<[A-Z_]+(?:-#\d+)?>")

EMOJI_RE = re.compile(r"\\u[0-9a-fA-F]{4}")

DIGIT_RE = re.compile(r"\d+(?:(?:[ \xa0\u202f]\d{3}(?!\d))|[.,:]\d+)*")

WORD_RE = re.compile(r"[а-яёА-ЯЁ]+")

EXACT_WORDS = frozenset("""
один одна одну два две двух три трех четыре четырех пять пяти шесть шести
семь семи восемь восьми девять девяти десять десяти сто пару пара тыс млн
мил руб рубль рубля рублей сотка сотку сотки сотке соткой сотен сотни сотню
лям ляма лямов ляму лямом лямон лимон лимона лимонов
""".split())

STEMS = tuple("""
миллион милион мильон полмиллион полмилион лям лимон тысяч тыщ тыр тис соточк
полтинник полтора полцены единичк пятерк десятк косар одиннадцат двенадцат
тринадцат четырнадцат пятнадцат шестнадцат семнадцат восемнадцат девятнадцат
двадцат тридцат сорок пятьдесят пятидесят писят пятьсят шестьдесят семьдесят
восемьдесят девяност двести двухсот триста трехсот четыреста четырехсот
пятьсот пятисот шестьсот семьсот восемьсот девятьсот
""".split())

FUZZY_STEMS = tuple(s for s in STEMS if len(s) >= 5)

def _ed1(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    mismatch = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    return a[mismatch:] == b[mismatch + 1:]

def _is_num_word(word):
    w = word.lower().replace("ё", "е")
    return w in EXACT_WORDS or w.startswith(STEMS) or (
        len(w) >= 5 and any(
            w[0] == base[0] and len(base) - 1 <= len(w) <= len(base) + 3
            and (_ed1(w[:len(base)], base) or _ed1(w, base))
            for base in FUZZY_STEMS
        )
    )

def find_anchors(text, digit_re=DIGIT_RE):
    masked = re.sub(
        f"{EMOJI_RE.pattern}|{TAG_RE.pattern}|{re.escape(MARKER)}",
        lambda m: " " * len(m[0]),
        text,
    )
    digits = [m.span() for m in digit_re.finditer(masked)]
    words = []
    for m in WORD_RE.finditer(masked):
        s, e = m.span()
        if any(
            (de <= s <= de + 2 and not masked[de:s].strip(". \xa0"))
            or (e <= ds <= e + 2 and not masked[e:ds].strip(". \xa0"))
            for ds, de in digits
        ):
            continue
        if _is_num_word(m[0]) or (m[0].lower() == "пол" and re.match(r"\s+цен", masked[e:], re.I)):
            if words and not masked[words[-1][1]:s].strip():
                words[-1] = (words[-1][0], e)
            else:
                words.append((s, e))
    return sorted(digits + words)

def preprocess_text(text, remove_emoji):
    return EMOJI_RE.sub("", text) if remove_emoji else text

def model_text(text, remove_emoji):
    return preprocess_text(text, remove_emoji).replace(MARKER, "<EXTRA_ID>")

def messages(row):
    return json.loads(row["payload"])

def _message_windows(row, remove_emoji, window):
    msgs = messages(row)
    prepared = [
        {"side": m["side"], "text": preprocess_text(m.get("text") or "", remove_emoji)}
        for m in msgs
    ]
    for idx, msg in enumerate(msgs):
        if msg["side"] is not False or not (msg.get("text") or "").strip():
            continue
        lo = max(0, idx - window[0])
        hi = min(len(msgs), idx + window[1] + 1)
        record = {"chat_id": str(row["chat_id"]), "vertical": row["vertical"], "msg_idx": idx}
        yield record, lo, prepared[lo:hi]

MARKED_DIGITS = re.compile(r"\d+(?:[\s\xa0]\d{3}(?!\d)|[.,:]\d+)*")

MAX_CHARS = 1200

def render_window(vertical, messages, index, focus, pos):
    header = f"vertical: {vertical}\n"
    center_prefix = "BUYER: "
    before, after = [], []
    for j, message in enumerate(messages):
        if j == index:
            continue
        role = "BUYER" if message["side"] is False else "SELLER"
        line = f'{role}: {message["text"]}'
        if j < index:
            before.append(line + "\n")
        else:
            after.append("\n" + line)
    center = focus[:pos] + MARKER + focus[pos:]
    budget = MAX_CHARS - len(header) - len(center_prefix)
    used = len(center) + sum(map(len, before)) + sum(map(len, after))
    while used > budget and (before or after):
        used -= len(before.pop(0) if len(before) >= len(after) else after.pop())
    if len(center) > budget:
        left = max(0, min(pos - (budget - len(MARKER)) // 2, len(center) - budget))
        center = center[left:left + budget]
    return header + "".join(before) + center_prefix + center + "".join(after)


VERTICALS = ("Goods", "Realty", "Services", "Transport")

QWEN_SYSTEM_PROMPT = "\n".join([
    "Ты — точный экстрактор ценовых предложений покупателя в диалогах Авито.",
    "Тебе даётся вертикаль объявления и фрагмент переписки (BUYER — покупатель, SELLER — продавец).",
    "В реплике покупателя маркером <extra_id_0> отмечен конкретный числовой кандидат.",
    "Твоя задача — определить, является ли ИМЕННО ЭТОТ отмеченный кандидат реальным ценовым предложением (оффером/торгом) покупателя за товар или услугу.",
    "Не считай ценой годы выпуска, пробег, размеры, объём двигателя, номера, даты, количество штук или чужую цену продавца.",
    "Формат ответа (СТРОГО одна строка, без пояснений и кавычек):",
    "- Если кандидат — валидная цена покупателя: <точный фрагмент из текста> | <нормализованная цена в рублях целым числом> | VALID",
    "- Если кандидат НЕ является ценой покупателя: NONE",
])

def build_qwen_prompt(raw_text: str) -> str:
    return (
        f"<|im_start|>system\n{QWEN_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        "Определи, является ли отмеченный маркером <extra_id_0> кандидат ценовым предложением покупателя.\n\n"
        f"{raw_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

COMPOUND_DOT_RE = re.compile(
    r"(?:т\.\s*р\.|млн\.\s*р\.|м\.\s*р\.|т\.\s*руб\.|млн\.\s*руб\.)$",
    re.IGNORECASE,
)

def clean_trailing_dot(s: str) -> str:
    s = s.strip()
    return s[:-1] if (s.endswith(".") and not COMPOUND_DOT_RE.search(s)) else s

def parse_prediction(pred_str: str):
    pred_str = re.sub(r"<think>.*?</think>", "", str(pred_str), flags=re.DOTALL).strip()
    pred_str = pred_str.splitlines()[0].strip() if pred_str else ""
    if not pred_str or pred_str == "NONE":
        return "NONE", 0, "NONE"
    parts = [p.strip() for p in pred_str.split("|")]
    if len(parts) >= 3 and parts[2].upper() == "VALID":
        raw = clean_trailing_dot(parts[0])
        try:
            norm = int(float(parts[1].replace(" ", "").replace("\xa0", "")))
        except ValueError:
            norm = 0
        if raw and raw != "NONE" and norm > 0:
            return raw, norm, "VALID"
    return "NONE", 0, "NONE"

def read_split(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        if "chat_id" not in columns or not columns.intersection({"text", "payload"}):
            raise ValueError("CSV должен содержать chat_id и колонку text или payload.")
        rows = list(reader)
    if not rows:
        raise ValueError("Во входном CSV нет строк.")

    seen = set()
    for line, row in enumerate(rows, 2):
        chat_id = row["chat_id"]
        if not chat_id or not chat_id.strip() or chat_id in seen:
            raise ValueError(f"Строка {line}: пустой или повторяющийся chat_id.")
        seen.add(chat_id)
        row["vertical"] = (row.get("vertical") or "").strip() or "Goods"
        if row["vertical"] not in VERTICALS:
            raise ValueError(f"Строка {line}: неизвестная категория {row['vertical']!r}.")
        payload = row.get("payload")
        if payload and payload.strip():
            try:
                messages = json.loads(payload)
            except ValueError as exc:
                raise ValueError(f"Строка {line}: некорректный JSON в payload.") from exc
            if not isinstance(messages, list) or not all(
                isinstance(message, dict) and isinstance(message.get("side"), bool)
                and isinstance(message.get("text"), str)
                for message in messages
            ):
                raise ValueError(f"Строка {line}: payload должен содержать сообщения с полями side и text.")
        else:
            row["payload"] = json.dumps([{"side": False, "text": row.get("text") or ""}], ensure_ascii=False)
    return rows


def qwen_candidates(rows):
    for row in rows:
        for record, start, messages in _message_windows(row, True, (3, 2)):
            messages = [dict(msg, text=model_text(msg["text"], False)) for msg in messages]
            index = record["msg_idx"] - start
            text = messages[index]["text"]
            for anchor_start, _ in find_anchors(text, MARKED_DIGITS):
                yield row["chat_id"], build_qwen_prompt(
                    render_window(row["vertical"], messages, index, text, anchor_start)
                )

RE_UESC = re.compile(r"\\u[0-9a-fA-F]{4}")

ANCHOR_RE = re.compile(
    r"(?:\d+[\s\xa0.,]*\d*(?:\s*(?:к|k|т|тр|т\.\s*р\.|тыс\.?|руб\.?|р\.?|млн\.?|лям\w*|₽|\$|€))?"
    r"|(?:один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|полтинник|миллион|миллиард|лям|лимон)(?:\s+(?:тысяч|миллионов|сотен|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот))?)",
    re.IGNORECASE,
)

TAIL_RE = re.compile(r"^\s{0,1}(?:к|k|т|тр|т\.\s*р\.|тыс\.?|руб\.?|р\.?|млн\.?|лям\w*|₽|\$|€)", re.IGNORECASE)

def clean_text(s: str) -> str:
    s = RE_UESC.sub("", str(s))
    return s.replace("\u200b", "").replace("\ufeff", "")

def insert_marker_safely(msg_text: str, start: int, end: int) -> str:
    prefix, anchor, suffix = msg_text[:start], msg_text[start:end], msg_text[end:]
    tail_match = TAIL_RE.match(suffix)
    if tail_match:
        tail = tail_match.group(0)
        return f"{prefix}{anchor}{tail}<extra_id_0>{suffix[len(tail):]}"
    return f"{prefix}<extra_id_0>{anchor}{suffix}"

def build_dialog_window(msgs, vertical: str, target_msg_idx: int, start: int, end: int, max_chars: int = 1200) -> str:
    lines = []
    for i, m in enumerate(msgs):
        role = "SELLER" if m.get("side") else "BUYER"
        txt = clean_text(m.get("text", ""))
        if i == target_msg_idx:
            txt = insert_marker_safely(txt, start, end)
        lines.append(f"{role}: {txt}")
    window = f"vertical: {vertical}\n" + "\n".join(lines[-8:])
    return window[-max_chars:] if len(window) > max_chars else window

def rut5_candidates(rows):
    for row in rows:
        cid = row["chat_id"]
        vertical = row["vertical"]
        if not row.get("payload"):
            yield cid, clean_text(row["text"])
            continue
        msgs = json.loads(row["payload"])
        found = False
        for index, message in enumerate(msgs):
            if message.get("side"):
                continue
            text = clean_text(message.get("text", ""))
            for match in ANCHOR_RE.finditer(text):
                found = True
                yield cid, build_dialog_window(msgs, vertical, index, *match.span())
        if not found:
            yield cid, f"vertical: {vertical}\nBUYER: "


@torch.inference_mode()
def predict(rows, tokenizer, model, batch_size):
    seq2seq = model.config.is_encoder_decoder
    get_candidates = rut5_candidates if seq2seq else qwen_candidates
    samples = list(get_candidates(rows))
    max_source_len = 512 if seq2seq else 640
    indices = sorted(range(len(samples)), key=lambda idx: len(samples[idx][1]))
    best = {}
    print(f"{len(rows)} chats, {len(samples)} candidates", flush=True)
    total = (len(indices) + batch_size - 1) // batch_size
    for step, offset in enumerate(range(0, len(indices), batch_size), 1):
        chosen = indices[offset:offset + batch_size]
        enc = tokenizer(
            [samples[idx][1] for idx in chosen], add_special_tokens=seq2seq,
            padding=True, truncation=True, max_length=max_source_len, return_tensors="pt",
        ).to(model.device)
        outputs = model.generate(
            **enc, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=32,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        if not seq2seq:
            outputs = outputs[:, enc.input_ids.shape[1]:]
        generated = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for idx, generated_text in zip(chosen, generated):
            cid = samples[idx][0]
            raw, norm, flag = parse_prediction(generated_text)
            if flag == "VALID" and (cid not in best or (norm, -idx) > best[cid][:2]):
                best[cid] = (norm, -idx, raw)
        if step == 1 or step % 25 == 0 or step == total:
            print(f"Batch {step}/{total}", flush=True)
    return {row["chat_id"]: best.get(row["chat_id"], (0, 0, "NONE"))[2] for row in rows}

def save_submission(path, rows, predictions):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows((row["chat_id"], predictions[row["chat_id"]]) for row in rows)
    temporary.replace(path)

def score(rows, predictions):
    result = {}
    for vertical in VERTICALS:
        matched = predicted = actual = 0
        for row in rows:
            if row["vertical"] != vertical:
                continue
            gold = row["target"] or "NONE"
            pred = predictions[row["chat_id"]]
            predicted += pred != "NONE"
            actual += gold != "NONE"
            matched += gold != "NONE" and pred == gold
        result[vertical] = 2 * matched / (predicted + actual) if predicted + actual else 0.0
    return {"macro_f1": sum(result.values()) / len(result), **result}


def load_model(name, device):
    checkpoint = MODELS[name]
    weights = checkpoint / "model.safetensors"
    if not weights.is_file() or weights.stat().st_size < 1024:
        raise FileNotFoundError(f"Нет весов в {checkpoint}. Выполните git lfs pull из каталога проекта.")

    causal = name == "qwen"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.padding_side = "left" if causal else "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if causal:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        )
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True)
    return tokenizer, model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="Извлечение цен покупателя из CSV.")
    parser.add_argument("--model", choices=MODELS, default="qwen")
    parser.add_argument("--input", type=Path, required=True, help="Входной CSV")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("--input и --output должны быть разными файлами.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна. Используйте --device cpu.")
    batch_size = args.batch_size if args.batch_size is not None else (32 if device == "cuda" else 8)
    if batch_size < 1:
        parser.error("--batch-size должен быть больше нуля.")
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))

    rows = read_split(args.input)
    print(f"{args.model} · {device}", flush=True)
    tokenizer, model = load_model(args.model, device)
    predictions = predict(rows, tokenizer, model, batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_submission(args.output, rows, predictions)
    print(f"{args.output}: {len(rows)} строк")
    if "target" in rows[0]:
        print(json.dumps(score(rows, predictions), ensure_ascii=False))


if __name__ == "__main__":
    main()
