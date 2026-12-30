"""Answer and judge steps. Models and prompts are fixed by the T07 proposal: do not edit."""
import re

GENERATOR, JUDGE = "qwen2.5vl:7b", "llama3.1:8b"
TOP_ITEMS = 8

ANSWER_PROMPT = """You are an assistant for Ministry of Health Malaysia (KKM) gastroenterologists reviewing colorectal endoscopy findings. Answer the question using only the retrieved items below. Each item has an ID, a type (TEXT, IMAGE or VIDEO), its label or source, and its content. Images and video frames are attached in the order listed.
Rules:
1. Cite the ID of every item you use, like [TXT-045], [IMG-012] or [VID-017 00:40-00:50].
2. When you mention an image or video, state its label.
3. If the items do not answer the question, reply only: "The retrieved items do not answer this question." Do not use outside knowledge.
4. Do not diagnose the patient. Keep the answer under 150 words.
Items: {retrieved_items}
Query image or clip, if any: {query_media}
Question: {question}
Answer:"""

JUDGE_PROMPT = """You are an evaluator assessing whether an AI assistant's answer for a Ministry of Health Malaysia (KKM) gastroenterologist is strictly supported by the retrieved items.
Retrieved items: {retrieved_items}
Answer: {answer}
Evaluate the faithfulness of the Answer using ONLY the Retrieved items above:
● 2 = every claim in the answer is supported by the retrieved items
● 1 = partly supported (some claims are supported, some are not or contain outside knowledge)
● 0 = not supported (the answer contradicts the items, cites incorrect items, or is entirely unsupported)
Reply with one digit: 0, 1 or 2."""


def format_items(items):
    return "\n".join(f"[{i['id']}] {i['type']} | label: {i['label']} | source: {i['source']} | "
                     f"content: {i['text']}" for i in items[:TOP_ITEMS])


def answer(question, items, images=(), query_media=None):
    import ollama
    note = "attached after the item frames" if query_media else "none"
    prompt = ANSWER_PROMPT.format(retrieved_items="\n" + format_items(items),
                                  query_media=note, question=question)
    attached = [str(p) for p in images] + ([str(query_media)] if query_media else [])
    r = ollama.chat(model=GENERATOR, options={"temperature": 0, "num_ctx": 16384},
                    messages=[{"role": "user", "content": prompt, "images": attached}])
    return r.message.content.strip()


def judge(items, text):
    import ollama
    prompt = JUDGE_PROMPT.format(retrieved_items="\n" + format_items(items), answer=text)
    r = ollama.chat(model=JUDGE, options={"temperature": 0, "num_ctx": 8192},
                    messages=[{"role": "user", "content": prompt}])
    m = re.search(r"[012]", r.message.content)
    return int(m.group()) if m else None
