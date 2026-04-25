# AutoResearch - AI 自主研究實驗室

## 專案目的說明

AutoResearch 是一個革命性的實驗專案，目標是讓 AI agent 自主進行 LLM 訓練研究。核心概念是：

1. **自主實驗循環**：AI agent 修改程式碼 → 訓練 5 分鐘 → 檢查結果 → 保留或丟棄 → 重複
2. **固定時間預算**：每次實驗固定 5 分鐘，確保結果可比較
3. **單一優化目標**：val_bpb（validation bits per byte）越低越好
4. **完全自主**：人類只需設定初始指令，AI 自主運作直到被中斷

### 為什麼需要這個專案？

傳統的 AI 研究需要研究人員手動調整超參數、修改架構、運行實驗，這個過程耗時且容易受到人類偏見影響。AutoResearch 讓 AI 自主探索最佳配置，可能發現人類未曾想到的優化方案。

### 預期成果

- 每小時約 12 個實驗
- 睡眠 8 小時可完成約 100 個實驗
- 醒來時看到完整的實驗日誌和改進的模型

---

## 安裝步驟

### 步驟 1：檢查 GPU

首先確認 Colab 分配了 GPU：

```python
!nvidia-smi
```

### 步驟 2：安裝依賴套件

安裝 PyTorch 和其他必要的套件：

```python
# 安裝 PyTorch（使用 CUDA 12.1 版本以相容 Colab）
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安裝其他依賴
!pip install pyarrow rustbpe tiktoken requests

# 安裝 Flash Attention（如果 GPU 支援）
!pip install flash-attn --no-build-isolation

print("依賴安裝完成！")
```

### 步驟 3：下載數據並訓練 Tokenizer

下載訓練數據並訓練 BPE tokenizer（這步驟只需執行一次）：

```python
# 創建 prepare.py
%%writefile prepare.py
"""
One-time data preparation for autoresearch experiments.
Downloads data shards and trains a BPE tokenizer.

Usage:
    python prepare.py                  # full prep (download + tokenizer)
    python prepare.py --num-shards 8   # download only 8 shards (for testing)

Data and tokenizer are stored in ~/.cache/autoresearch/.
"""

import os
import sys
import time
import math
import argparse
import pickle
from multiprocessing import Pool

import requests
import pyarrow.parquet as pq
import rustbpe
import tiktoken
import torch

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 2048       # context length
TIME_BUDGET = 300        # training time budget in seconds (5 minutes)
EVAL_TOKENS = 524288     # number of tokens for val eval

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")
DATA_DIR = os.path.join(CACHE_DIR, "data")
TOKENIZER_DIR = os.path.join(CACHE_DIR, "tokenizer")
BASE_URL = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"
MAX_SHARD = 6542 # the last datashard is shard_06542.parquet
VAL_SHARD = MAX_SHARD  # pinned validation shard (shard_06542)
VAL_FILENAME = f"shard_{VAL_SHARD:05d}.parquet"
VOCAB_SIZE = 8192

# BPE split pattern (GPT-4 style, with \p{N}{1,2} instead of {1,3})
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

SPECIAL_TOKENS = [f"<|reserved_{i}|>" for i in range(4)]
BOS_TOKEN = "***"

# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def download_single_shard(index):
    """Download one parquet shard with retries. Returns True on success."""
    filename = f"shard_{index:05d}.parquet"
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        return True

    url = f"{BASE_URL}/{filename}"
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            temp_path = filepath + ".tmp"
            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.rename(temp_path, filepath)
            print(f"  Downloaded {filename}")
            return True
        except (requests.RequestException, IOError) as e:
            print(f"  Attempt {attempt}/{max_attempts} failed for {filename}: {e}")
            for path in [filepath + ".tmp", filepath]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            if attempt < max_attempts:
                time.sleep(2 ** attempt)
    return False


def download_data(num_shards, download_workers=8):
    """Download training shards + pinned validation shard."""
    os.makedirs(DATA_DIR, exist_ok=True)
    num_train = min(num_shards, MAX_SHARD)
    ids = list(range(num_train))
    if VAL_SHARD not in ids:
        ids.append(VAL_SHARD)

    # Count what's already downloaded
    existing = sum(1 for i in ids if os.path.exists(os.path.join(DATA_DIR, f"shard_{i:05d}.parquet")))
    if existing == len(ids):
        print(f"Data: all {len(ids)} shards already downloaded at {DATA_DIR}")
        return

    needed = len(ids) - existing
    print(f"Data: downloading {needed} shards ({existing} already exist)...")

    workers = max(1, min(download_workers, needed))
    with Pool(processes=workers) as pool:
        results = pool.map(download_single_shard, ids)

    ok = sum(1 for r in results if r)
    print(f"Data: {ok}/{len(ids)} shards ready at {DATA_DIR}")

# ---------------------------------------------------------------------------
# Tokenizer training
# ---------------------------------------------------------------------------

def list_parquet_files():
    """Return sorted list of parquet file paths in the data directory."""
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".parquet") and not f.endswith(".tmp"))
    return [os.path.join(DATA_DIR, f) for f in files]


def text_iterator(max_chars=1_000_000_000, doc_cap=10_000):
    """Yield documents from training split (all shards except pinned val shard)."""
    parquet_paths = [p for p in list_parquet_files() if not p.endswith(VAL_FILENAME)]
    nchars = 0
    for filepath in parquet_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx)
            for text in rg.column("text").to_pylist():
                doc = text[:doc_cap] if len(text) > doc_cap else text
                nchars += len(doc)
                yield doc
                if nchars >= max_chars:
                    return


def train_tokenizer():
    """Train BPE tokenizer using rustbpe, save as tiktoken pickle."""
    tokenizer_pkl = os.path.join(TOKENIZER_DIR, "tokenizer.pkl")
    token_bytes_path = os.path.join(TOKENIZER_DIR, "token_bytes.pt")

    if os.path.exists(tokenizer_pkl) and os.path.exists(token_bytes_path):
        print(f"Tokenizer: already trained at {TOKENIZER_DIR}")
        return

    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    parquet_files = list_parquet_files()
    if len(parquet_files) < 2:
        print("Tokenizer: need at least 2 data shards (1 train + 1 val). Download more data first.")
        sys.exit(1)

    # --- Train with rustbpe ---
    print("Tokenizer: training BPE tokenizer...")
    t0 = time.time()

    tokenizer = rustbpe.Tokenizer()
    vocab_size_no_special = VOCAB_SIZE - len(SPECIAL_TOKENS)
    tokenizer.train_from_iterator(text_iterator(), vocab_size_no_special, pattern=SPLIT_PATTERN)

    # Build tiktoken encoding from trained merges
    pattern = tokenizer.get_pattern()
    mergeable_ranks = {bytes(k): v for k, v in tokenizer.get_mergeable_ranks()}
    tokens_offset = len(mergeable_ranks)
    special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}
    enc = tiktoken.Encoding(
        name="rustbpe",
        pat_str=pattern,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )

    # Save tokenizer
    with open(tokenizer_pkl, "wb") as f:
        pickle.dump(enc, f)

    t1 = time.time()
    print(f"Tokenizer: trained in {t1 - t0:.1f}s, saved to {tokenizer_pkl}")

    # --- Build token_bytes lookup for BPB evaluation ---
    print("Tokenizer: building token_bytes lookup...")
    special_set = set(SPECIAL_TOKENS)
    token_bytes_list = []
    for token_id in range(enc.n_vocab):
        token_str = enc.decode([token_id])
        if token_str in special_set:
            token_bytes_list.append(0)
        else:
            token_bytes_list.append(len(token_str.encode("utf-8")))
    token_bytes_tensor = torch.tensor(token_bytes_list, dtype=torch.int32)
    torch.save(token_bytes_tensor, token_bytes_path)
    print(f"Tokenizer: saved token_bytes to {token_bytes_path}")

    # Sanity check
    test = "Hello world! Numbers: 123. Unicode: 你好"
    encoded = enc.encode_ordinary(test)
    decoded = enc.decode(encoded)
    assert decoded == test, f"Tokenizer roundtrip failed: {test!r} -> {decoded!r}"
    print(f"Tokenizer: sanity check passed (vocab_size={enc.n_vocab})")

# ---------------------------------------------------------------------------
# Runtime utilities (imported by train.py)
# ---------------------------------------------------------------------------

class Tokenizer:
    """Minimal tokenizer wrapper. Training is handled above."""

    def __init__(self, enc):
        self.enc = enc
        self.bos_token_id = enc.encode_single_token(BOS_TOKEN)

    @classmethod
    def from_directory(cls, tokenizer_dir=TOKENIZER_DIR):
        with open(os.path.join(tokenizer_dir, "tokenizer.pkl"), "rb") as f:
            enc = pickle.load(f)
        return cls(enc)

    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode(self, text, prepend=None, num_threads=8):
        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.enc.encode_single_token(prepend)
        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend_id)
        elif isinstance(text, list):
            ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
            if prepend is not None:
                for row in ids:
                    row.insert(0, prepend_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")
        return ids

    def decode(self, ids):
        return self.enc.decode(ids)


def get_token_bytes(device="cpu"):
    path = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
    with open(path, "rb") as f:
        return torch.load(f, map_location=device)


def _document_batches(split, tokenizer_batch_size=128):
    """Infinite iterator over document batches from parquet files."""
    parquet_paths = list_parquet_files()
    assert len(parquet_paths) > 0, "No parquet files found. Run prepare.py first."
    val_path = os.path.join(DATA_DIR, VAL_FILENAME)
    if split == "train":
        parquet_paths = [p for p in parquet_paths if p != val_path]
    else:
        parquet_paths = [val_path]
    epoch = 1
    while True:
        for filepath in parquet_paths:
            pf = pq.ParquetFile(filepath)
            for rg_idx in range(pf.num_row_groups):
                rg = pf.read_row_group(rg_idx)
                batch = rg.column('text').to_pylist()
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size], epoch
        epoch += 1


def make_dataloader(tokenizer, B, T, split, buffer_size=1000):
    """
    BOS-aligned dataloader with best-fit packing.
    Every row starts with BOS. Documents packed using best-fit to minimize cropping.
    When no document fits remaining space, crops shortest doc to fill exactly.
    100% utilization (no padding).
    """
    assert split in ["train", "val"]
    row_capacity = T + 1
    batches = _document_batches(split)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    epoch = 1

    def refill_buffer():
        nonlocal epoch
        doc_batch, epoch = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token)
        doc_buffer.extend(token_lists)

    # Pre-allocate buffers: [inputs (B*T) | targets (B*T)]
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=True)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device="cuda")
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    row_buffer[row_idx, pos:pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
                else:
                    # No doc fits — crop shortest to fill remaining
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        yield inputs, targets, epoch

# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_bpb(model, tokenizer, batch_size):
    """
    Bits per byte (BPB): vocab size-independent evaluation metric.
    Sums per-token cross-entropy (in nats), sums target byte lengths,
    then converts nats/byte to bits/byte. Special tokens (byte length 0)
    are excluded from both sums.
    Uses fixed MAX_SEQ_LEN so results are comparable across configs.
    """
    token_bytes = get_token_bytes(device="cuda")
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    steps = EVAL_TOKENS // (batch_size * MAX_SEQ_LEN)
    total_nats = 0.0
    total_bytes = 0
    for _ in range(steps):
        x, y, _ = next(val_loader)
        loss_flat = model(x, y, reduction='none').view(-1)
        y_flat = y.view(-1)
        nbytes = token_bytes[y_flat]
        mask = nbytes > 0
        total_nats += (loss_flat * mask).sum().item()
        total_bytes += nbytes.sum().item()
    return total_nats / (math.log(2) * total_bytes)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare data and tokenizer for autoresearch")
    parser.add_argument("--num-shards", type=int, default=10, help="Number of training shards to download (-1 = all). Val shard is always pinned.")
    parser.add_argument("--download-workers", type=int, default=8, help="Number of parallel download workers")
    args = parser.parse_args()

    num_shards = MAX_SHARD if args.num_shards == -1 else args.num_shards

    print(f"Cache directory: {CACHE_DIR}")
    print()

    # Step 1: Download data
    download_data(num_shards, download_workers=args.download_workers)
    print()

    # Step 2: Train tokenizer
    train_tokenizer()
    print()
    print("Done! Ready to train.")
```

```python
# 執行數據準備（下載 10 個 shards 用於測試）
!python prepare.py --num-shards 10
```

---

## 專案程式架構及原理說明

### 整體架構

AutoResearch 專案由三個核心檔案組成：

1. **prepare.py** - 固定不變的基礎設施
   - 數據下載和管理
   - BPE tokenizer 訓練
   - Dataloader 實現
   - 評估指標計算（val_bpb）

2. **train.py** - AI agent 修改的目標
   - GPT 模型架構
   - 優化器實現（Muon + AdamW）
   - 訓練迴圈
   - 超參數配置

3. **program.md** - 人類編寫的 agent 指令
   - 實驗設置流程
   - 實驗循環規則
   - 結果記錄格式

### 核心原理

#### 1. 固定時間預算

每次訓練固定 5 分鐘（300 秒），這樣設計的好處：
- 實驗結果可直接比較，不受模型大小、批次大小影響
- 自動找到在該時間預算下的最佳配置
- 預測性強，可以估算實驗進度

#### 2. val_bpb 評估指標

**Bits Per Byte (BPB)** 是詞彙大小無關的評估指標：

```
BPB = (總交叉熵 nats) / (總位元組數 × log(2))
```

為什麼選 BPB 而不是 perplexity？
- Perplexity = 2^cross_entropy，受詞彙大小影響
- BPB 直接衡量壓縮效率，與詞彙大小無關
- 可以公平比較不同詞彙大小的模型

#### 3. Value Embedding (ResFormer)

這是模型的一個關鍵創新：

```python
# Value residual (ResFormer): mix in value embedding with input-dependent gate per head
if ve is not None:
    ve = ve.view(B, T, self.n_kv_head, self.head_dim)
    gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
    v = v + gate.unsqueeze(-1) * ve
```

原理：
- 為每個 layer 訓練獨立的 value embedding
- 使用可學習的 gate 混合 value embedding 和計算出的 value
- 類似 residual connection，但針對 attention 的 value
- 可以讓模型「記住」某些 token 的 value 表示

#### 4. Sliding Window Attention

使用滑動窗口模式（如 "SSSL"）：
- S = Short window (sequence_len / 2)
- L = Long window (sequence_len)
- 最後一層總是使用 full context

好處：
- 減少計算量
- 保持長距離依賴能力
- 靈活的注意力模式

#### 5. Muon + AdamW 優化器

**Muon** 是專為矩陣參數設計的優化器：
- 使用 Nesterov momentum
- Polar express orthogonalization（保持矩陣正交性）
- NorMuon variance reduction（方差減少）
- Cautious weight decay（謹慎權重衰減）

**AdamW** 用於非矩陣參數（embeddings、scalars）

為什麼分開優化？
- 矩陣參數需要保持正交性以避免梯度消失/爆炸
- Embeddings 和 scalars 需要不同的學習率
- 混合優化器可以兼顧效率和穩定性

#### 6. RMSNorm

```python
def norm(x):
    return F.rms_norm(x, (x.size(-1),))
```

RMSNorm 比 LayerNorm 更簡單高效：
- 不需要計算 mean
- 只需要 RMS（均方根）
- 訓練更穩定

#### 7. Rotary Positional Embeddings (RoPE)

```python
def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., :]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)
```

RoPE 的優勢：
- 旋轉位置編碼，保持相對位置信息
- 可以外推到更長的序列
- 計算高效

#### 8. Per-Layer Scalars

```python
self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))

# 在 forward 中
x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
```

這是另一個創新：
- 每層有獨立的 residual scaling
- 可以混合當前層輸出和初始輸入
- 提供額外的靈活性和表達能力

#### 9. Softcap Logits

```python
softcap = 15
logits = self.lm_head(x)
logits = logits.float()
logits = softcap * torch.tanh(logits / softcap)
```

Softcap 的作用：
- 限制 logits 的範圍
- 防止訓練早期的極端值
- 提高訓練穩定性

---

## 實驗步驟說明

### 基礎實驗流程

#### 步驟 1：建立基線（Baseline）

首先運行預設配置，建立基線性能。

記錄基線結果：
- val_bpb: ______
- peak_vram_mb: ______
- num_params_M: ______

---

## 不同的實驗設計

### 實驗 1：調整學習率

**假設**：增加學習率可以加快收斂，但可能導致不穩定。

修改 train.py 中的學習率參數：

運行實驗 1：

### 實驗 2：調整模型深度

**假設**：更深的模型可以捕獲更複雜的模式，但需要更多計算。

修改 DEPTH 參數：

運行實驗 2：

### 實驗 3：調整窗口模式

**假設**：不同的窗口模式會影響長距離依賴的捕獲能力。

修改 WINDOW_PATTERN：

運行實驗 3：

### 實驗 4：調整批次大小

**假設**：更大的批次大小可以提供更穩定的梯度，但可能導致泛化能力下降。

修改 TOTAL_BATCH_SIZE 和 DEVICE_BATCH_SIZE：

運行實驗 4：

### 實驗 5：調整 Weight Decay

**假設**：增加 weight decay 可以防止過擬合，但可能減慢收斂。

修改 WEIGHT_DECAY：

運行實驗 5：

### 實驗 6：添加 Warmup

**假設**：添加 warmup 可以提高訓練穩定性。

修改 WARMUP_RATIO：

運行實驗 6：

### 實驗 7：禁用 Value Embedding

**假設**：Value embedding 可能增加不必要的複雜性。

修改 has_ve 函數：

運行實驗 7：

### 實驗 8：調整 Softcap

**假設**：調整 softcap 可以改善訓練穩定性。

修改 forward 函數中的 softcap：

運行實驗 8：

---

## 結果分析

收集所有實驗的結果並進行比較：

```python
# 提取所有實驗的結果
import re

def extract_results(log_file):
    with open(log_file, 'r') as f:
        content = f.read()
    
    val_bpb = re.search(r'val_bpb:\s+([\d.]+)', content)
    peak_vram = re.search(r'peak_vram_mb:\s+([\d.]+)', content)
    num_params = re.search(r'num_params_M:\s+([\d.]+)', content)
    mfu = re.search(r'mfu_percent:\s+([\d.]+)', content)
    
    return {
        'val_bpb': float(val_bpb.group(1)) if val_bpb else None,
        'peak_vram_mb': float(peak_vram.group(1)) if peak_vram else None,
        'num_params_M': float(num_params.group(1)) if num_params else None,
        'mfu_percent': float(mfu.group(1)) if mfu else None,
    }

# 收集所有實驗結果
experiments = ['baseline', 'exp1', 'exp2', 'exp3', 'exp4', 'exp5', 'exp6', 'exp7', 'exp8']
results = {}
for exp in experiments:
    try:
        results[exp] = extract_results(f'{exp}.log')
    except FileNotFoundError:
        print(f"Warning: {exp}.log not found")

# 顯示結果表格
print("\n實驗結果比較：")
print("="*80)
print(f"{'實驗':<12} {'val_bpb':<12} {'peak_vram_mb':<15} {'num_params_M':<15} {'mfu_%':<10}")
print("-"*80)
for exp, res in results.items():
    print(f"{exp:<12} {res['val_bpb']:<12.6f} {res['peak_vram_mb']:<15.1f} {res['num_params_M']:<15.1f} {res['mfu_percent']:<10.1f}")

# 找出最佳實驗
best_exp = min(results.items(), key=lambda x: x[1]['val_bpb'] if x[1]['val_bpb'] else float('inf'))
print("\n最佳實驗：")
print(f"  {best_exp[0]}: val_bpb = {best_exp[1]['val_bpb']:.6f}")
```

---

## 結論與建議

### 實驗總結

通過這些實驗，我們可以：

1. **了解不同超參數的影響**：學習率、批次大小、weight decay 等如何影響模型性能
2. **探索架構變化**：模型深度、窗口模式、value embedding 等的影響
3. **優化訓練策略**：warmup、softcap 等技巧的效果

### 進階實驗建議

1. **組合優化**：嘗試將多個有效的改進組合在一起
2. **網格搜索**：系統地搜索超參數空間
3. **架構搜索**：嘗試不同的注意力機制、激活函數等
4. **數據增強**：嘗試不同的數據預處理方法

### 自主研究模式

要啟動完全自主的研究模式，您可以：

1. 使用 AI agent（如 Claude、Codex）
2. 提供 `program.md` 作為指令
3. 讓 agent 自主修改 `train.py` 並運行實驗
4. agent 會自動記錄結果並決定是否保留改進

### 注意事項

1. **GPU 限制**：Colab 的 GPU 資源有限，可能需要調整批次大小
2. **時間限制**：Colab 有運行時間限制，長時間實驗可能被中斷
3. **存儲限制**：日誌文件可能佔用大量空間
4. **網絡問題**：下載數據時可能遇到網絡問題

---

## 參考資料

1. [AutoResearch GitHub Repository](https://github.com/karpathy/autoresearch)
2. [NanoChat](https://github.com/karpathy/nanochat)
3. [Flash Attention](https://arxiv.org/abs/2205.14135)
4. [Muon Optimizer](https://arxiv.org/abs/2310.09133)
5. [RMSNorm](https://arxiv.org/abs/1910.07467)
6. [RoPE](https://arxiv.org/abs/2104.09864)

---

## 授權聲明

本專案基於 MIT 授權，原始代碼來自 Andrej Karpathy 的 AutoResearch 專案。

