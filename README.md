# EcoChain（Vercel 版）

生態系經營遊戲。FastAPI 後端 + 單頁前端，GNN 推論用純 numpy，可部署在 Vercel 免費方案（Hobby，限非商業用途）。

```
瀏覽器 ── ecochain_v6_redesign.html（由 FastAPI 的 / 提供）
   ↕ 同網域 HTTP
FastAPI（main.py）── 一個 Vercel Python Function
   ├─ models/gnn.py        3 層 GAT 推論（numpy，直接讀 .pt 權重，不需 PyTorch）
   ├─ models/recommend.py  規則式推薦 + 真實食物網來源
   └─ models/firebase_db.py Firestore（帳號 / 存檔 / 排行榜 / analytics）
```

## 檔案

| 檔案 | 用途 |
|---|---|
| `main.py` | FastAPI 入口（Vercel 會自動偵測 `app`） |
| `models/gnn.py` | GNN 推論 |
| `models/ecochain_gnn.pt` | GNN 權重 |
| `species2vec.pt` | 物種 embedding（GNN 節點特徵） |
| `models/recommend.py` | 推薦理由（食物網、文獻、Jaccard） |
| `real_food_webs.json` | 真實食物網資料 |
| `models/firebase_db.py` | Firestore 存取 |
| `ecochain_v6_redesign.html` | 前端 |
| `requirements.txt` | 依賴：fastapi、pydantic、firebase-admin、python-dotenv、numpy、uvicorn |

## 本地執行

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy env.example .env      # 有 serviceAccountKey.json 的話放在根目錄
uvicorn main:app --reload
```

打開 http://localhost:8000 。

## 部署到 Vercel

1. 把這個資料夾推到 GitHub。
2. 在 Vercel「Add New → Project」匯入該 repo，Framework Preset 會自動辨識為 FastAPI，不用設定 build 指令。
3. 在 **Settings → Environment Variables** 加入：

   | 名稱 | 值 |
   |---|---|
   | `FIREBASE_CREDS_JSON` | `serviceAccountKey.json` 的完整內容（整份 JSON 貼上） |
   | `TOKEN_SECRET` | 一串夠長的隨機字串（例如 `python -c "import secrets;print(secrets.token_hex(32))"`） |
   | `ENV` | `production`（關閉 `/docs`） |

4. Deploy。之後每次 push 到 GitHub 都會自動重新部署。

> `serviceAccountKey.json` 與 `.env` 已在 `.gitignore`，不會被推上 GitHub。

## 更新模型

線上不做訓練（原本的 `/retrain` 已移除）。在原始專案（有 PyTorch 的環境）跑 `train.py` 後：

1. 把新的 `models/ecochain_gnn.pt`（以及有重訓的話 `species2vec.pt`）複製到這個專案的相同位置。
2. commit + push，Vercel 會自動部署新權重。

`models/gnn.py` 直接解析 PyTorch 的 `.pt` 檔，不需要轉檔。模型架構（層數、hidden size、heads）若有改，`models/gnn.py` 也要同步修改。

## 已知限制

- 限流（rate limit）存在記憶體，每個 Vercel instance 各自計數，冷啟動會歸零。
- Hobby 方案免費額度用完時，專案可能被暫停到下個週期。
