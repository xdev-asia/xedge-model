# xedge-model

Công cụ để fine-tune, chuyển đổi và đo model ngôn ngữ chạy trên điện thoại cho ứng dụng xEdge (LiteRT-LM, định dạng `.litertlm`).

Trạng thái: đang thử nghiệm. Chưa có model fine-tune nào được phát hành.

## Có gì

| Thư mục | Nội dung |
|---|---|
| `eval/` | Bộ đo tỉ lệ gọi tool đúng: 15 tool của xEdge (`tools.json`), 61 câu kiểm tra (`eval_vi.jsonl`), script chấm (`eval_tools.py`) |
| `scripts/convert.sh` | Chuyển model Hugging Face sang `.litertlm` với trọng số 4-bit |

## Cài đặt

Cần Python 3.12.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Dùng

Đo model gốc, rồi đo model đã fine-tune, và so hai kết quả:

```
.venv/bin/python eval/eval_tools.py --model google/gemma-4-E2B-it --out runs/baseline.json
```

Chuyển sang `.litertlm`:

```
PATH=.venv/bin:$PATH scripts/convert.sh google/gemma-4-E2B-it out/gemma-4-e2b
```

## Số đo chuyển đổi

Model gốc, chưa fine-tune, trên MacBook M3 Max 36 GB (2026-12-06):

| Model | File `.litertlm` | Thời gian | Bộ nhớ đỉnh |
|---|---|---|---|
| Qwen3-0.6B | 344 MB | 4 phút | 26 GB |
| Gemma 4 E2B | 3,12 GB | 20 phút | 49 GB (có dùng swap) |

## Giấy phép

Apache-2.0, xem file `LICENSE`.
