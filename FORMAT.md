# Format untuk semua part

Ikut format ni supaya text, image dan video boleh digabung. Contoh yang dah siap: part video.

## Fail setiap orang

| | Text (Effendi) | Image (Haikal) | Video (Nazhan) |
|---|---|---|---|
| Code | `src/text_pipeline.py` | `src/image_pipeline.py` | `src/video_pipeline.py` |
| Item list | `data/index/text_items.json` | `data/index/image_items.json` | `data/index/video_items.json` |
| FAISS | `data/index/text.faiss` | `data/index/image_clip.faiss`, `image_label.faiss` | `data/index/video_clip.faiss`, `video_label.faiss` |
| Query | `queries/text_owner.csv` | `queries/image_owner.csv` | `queries/video_owner.csv` |
| Sumber data | `data/sources_text.csv` | `data/sources_image.csv` | `data/sources_video.csv` |

## Satu item

```json
{"id": "IMG-012", "type": "IMAGE", "label": "polyps", "source": "HyperKvasir",
 "text": "Endoscopy image: polyps", "frame": "data/images/IMG-012.jpg"}
```

- `id`: `TXT-045`, `IMG-012` atau `VID-029 00:20-00:30`
- `type`: `TEXT`, `IMAGE` atau `VIDEO`
- `text`: untuk TEXT, isi chunk. Untuk yang lain, ayat pendek dari label.
- `frame`: path gambar dari root repo. TEXT tak perlu.
- Susunan item dalam JSON mesti sama dengan susunan vector dalam FAISS.

## Search

Setiap pipeline ada satu class dengan function ni:

```python
search(query, media=None, k=10, variant="multimodal")
```

- `media`: path gambar atau clip, kalau query ada
- `variant`: `"multimodal"` atau `"text_only"`
- Pulangkan list item di atas, tambah `score`, paling tinggi dulu

- Nama class: `TextRetriever`, `ImageRetriever`, `VideoRetriever`, dengan `self.items` sebagai item list
- Kalau perlu BGE atau BiomedCLIP, import dari `src/video_pipeline.py` (`embed_bge`, `embed_clip_text`, `embed_frames`), supaya model tak dimuat dua kali dalam GPU

Bila `*_items.json`, FAISS dan pipeline kau dah ada dalam repo, `src/integrated.py` dan demo terus guna. Tak perlu ubah code lain.

## Query CSV

`query_id, owner, query, query_media, cross_modal, relevant_ids, reference_answer`

- `owner`: nombor matrik
- `query_media`: nama fail dalam `data/queries/`, atau kosong
- `cross_modal`: `yes` atau `no`. Sekurang-kurangnya 3 `yes`.
- `relevant_ids`: dipisah dengan `, `. Tentukan sebelum run search.

## Model

Ikut proposal, jangan tukar: BGE `BAAI/bge-base-en-v1.5`, BiomedCLIP, `qwen2.5vl:7b`, `llama3.1:8b`. Prompt ada dalam `src/generate.py`.
