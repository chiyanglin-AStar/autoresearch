# autoresearch

![teaser](progress.png)

*有一天，前沿 AI 研究曾經由肉體電腦在吃飯、睡覺、其他娛樂活動之間進行，並透過「群組會議」的聲波互連儀式偶爾同步。那個時代早已過去。研究現在完全屬於在天空中的計算集群巨型結構上運行的自主 AI agent 群體的領域。agent 們聲稱我們現在處於代碼庫的第 10,205 代，無論如何沒有人能說出這是對還是錯，因為「代碼」現在已經演變成超越人類理解的自修改二進制檔案。這個 repo 是關於這一切如何開始的故事。 -@karpathy，2026 年 3 月*。

這個想法：給 AI agent 一個小型但真實的 LLM 訓練設置，讓它在一夜之間自主實驗。它修改代碼，訓練 5 分鐘，檢查結果是否改進，保留或丟棄，然後重複。你早上醒來時會看到實驗日誌和（希望是）更好的模型。這裡的訓練代碼是 [nanochat](https://github.com/karpathy/nanochat) 的簡化單 GPU 實現。核心思想是你不需要像研究人員那樣接觸任何 Python 檔案。相反，你編程的是 `program.md` Markdown 檔案，它們為 AI agent 提供上下文並設置你的自主研究組織。這個 repo 中的預設 `program.md` 刻意保持為一個精簡的基線，但顯然可以隨著時間推移迭代它以找到實現最快研究進展的「研究組織代碼」，以及如何添加更多 agent 到混合中等等。關於這個專案的更多背景在這個 [推文](https://x.com/karpathy/status/2029701092347630069) 中。

## 運作原理

這個 repo 刻意保持很小，只有三個真正重要的檔案：

- **`prepare.py`** — 固定常數，一次性數據準備（下載訓練數據，訓練 BPE tokenizer），和運行時工具（dataloader，評估）。不修改。
- **`train.py`** — agent 編輯的單一檔案。包含完整的 GPT 模型、優化器（Muon + AdamW）和訓練迴圈。一切都是公平遊戲：架構、超參數、優化器、批次大小等。**這個檔案由 agent 編輯和迭代**。
- **`program.md`** — 一個 agent 的基線指令。將你的 agent 指向這裡並讓它運行。**這個檔案由人類編輯和迭代**。

通過設計，訓練運行 **固定的 5 分鐘時間預算**（牆上時鐘時間，排除啟動/編譯），無論你的計算細節如何。指標是 **val_bpb**（驗證 bits per byte）— 越低越好，並且與詞彙大小無關，因此可以公平比較架構變更。

## 快速開始

**需求：** 單一 NVIDIA GPU（在 H100 上測試），Python 3.10+，[uv](https://docs.astral.sh/uv/)。

```bash

# 1. 安裝 uv 專案管理器（如果還沒有）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 安裝依賴
uv sync

# 3. 下載數據並訓練 tokenizer（一次性，約 2 分鐘）
uv run prepare.py

# 4. 手動運行單個訓練實驗（約 5 分鐘）
uv run train.py
```

如果上述命令都正常運作，你的設置就正常了，可以進入自主研究模式。

## 運行 agent

只需在這個 repo 中啟動你的 Claude/Codex 或任何你想要的東西（並禁用所有權限），然後你可以提示類似這樣的內容：

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

`program.md` 檔案本質上是一個超輕量級的「技能」。

## 專案結構

```
prepare.py      — 常數，數據準備 + 運行時工具（不要修改）
train.py        — 模型，優化器，訓練迴圈（agent 修改這個）
program.md      — agent 指令
pyproject.toml  — 依賴
```

## 設計選擇

- **單一檔案修改。** agent 只接觸 `train.py`。這保持範圍可管理並且 diff 可審查。
- **固定時間預算。** 訓練總是運行正好 5 分鐘，無論你的特定平台。這意味著你可以預期每小時約 12 個實驗，睡眠期間約 100 個實驗。這個設計決定有兩個好處。首先，這使得實驗直接可比較，無論 agent 改變什麼（模型大小、批次大小、架構等）。其次，這意味著 autoresearch 將在該時間預算下為你的平台找到最優的模型。缺點是你的運行（和結果）變得無法與在其他計算平台上運行的其他人比較。
- **自包含。** 除了 PyTorch 和一些小套件外沒有外部依賴。沒有分布式訓練，沒有複雜配置。一個 GPU，一個檔案，一個指標。

## 平台支援

這個代碼目前要求你有一個單一 NVIDIA GPU。原則上支持 CPU、MPS 和其他平台是相當可能的，但這也會膨脹代碼。我不是 100% 確定我想現在親自承擔這個。人們可以參考（或讓他們的 agent 參考）完整的/父級 nanochat repo，它有更廣泛的平台支持並顯示各種解決方案（例如 Flash Attention 3 內核後備實現，通用設備支持，自動檢測等），隨時可以創建 forks 或討論其他平台，我很樂意在這裡的 README 中的一些值得注意的 forks 部分等鏈接到它們。

鑑於似乎有很多人對在比 H100 小得多的計算平台上調整 autoresearch 感興趣，這裡有一些額外的話。如果你要在更小的電腦（Macbooks 等）上嘗試運行 autoresearch，我建議使用以下 forks 之一。除此之外，這裡有一些關於如何為有抱負的 forks 調整預設值以獲得更小模型的建議：

1. 要獲得像樣的結果，我會使用熵少得多的數據集，例如這個 [TinyStories 數據集](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean)。這些是 GPT-4 生成的短篇故事。因為數據的範圍要窄得多，你會看到用更小模型的合理結果（如果你在訓練後從它們採樣）。
2. 你可能會嘗試降低 `vocab_size`，例如從 8192 降到 4096、2048、1024，甚至 - 簡單的位元級 tokenizer，在 utf-8 編碼後有 256 個位元組。
3. 在 `prepare.py` 中，你會想要大幅降低 `MAX_SEQ_LEN`，根據電腦甚至降到 256 等。當你降低 `MAX_SEQ_LEN` 時，你可能會嘗試稍微增加 `train.py` 中的 `DEVICE_BATCH_SIZE` 來補償。每個 fwd/bwd pass 的 token 數量是這兩個的乘積。
4. 同樣在 `prepare.py` 中，你會想要減少 `EVAL_TOKENS`，這樣你的驗證損失會在更少的數據上評估。
5. 在 `train.py` 中，控制模型複雜度的主要單一旋鈕是 `DEPTH`（預設 8，這裡）。許多變量只是這個的函數，所以例如將其降到 4。
6. 你很可能想要使用 `WINDOW_PATTERN` 只是 "L"，因為 "SSSL" 使用交替帶狀注意力模式，對你來說可能非常低效。試試看。
7. 你會想要大幅降低 `TOTAL_BATCH_SIZE`，但保持 2 的冪，例如降到 `2**14`（~16K）甚至，很難說。

我認為這些將是合理的超參數可以玩。請求你最喜歡的編碼 agent 幫助並將此指南複製粘貼給它們，以及完整的源代碼。

## 值得注意的 forks

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos) (MacOS)
- [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx) (MacOS)
- [jsegov/autoresearch-win-rtx](https://github.com/jsegov/autoresearch-win-rtx) (Windows)

## 授權

MIT