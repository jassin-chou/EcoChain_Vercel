"""
EcoChain GNN Model（純 numpy 推論版）
=====================================
線上推論不依賴 PyTorch / torch-geometric，只用 numpy，
好讓整個後端能塞進 Vercel Python Function 的 500 MB 限制。

權重仍然是原本 train.py 產生的 `models/ecochain_gnn.pt` 與 `species2vec.pt`：
這兩個檔案本質上是 zip（pickle + 原始 tensor bytes），這裡用 `_load_pt()`
直接解析成 numpy array，所以**重新訓練後只要把新的 .pt 檔複製過來 commit 即可**，
不需要額外的轉檔步驟。

Architecture（與訓練時的 PyTorch 版完全相同）:
  - Node features (17d): Species2Vec embedding (16d) + log_count (1d)
    ↑ 如果 species2vec.pt 不存在，fallback 到原本手工設計的 5 維特徵
  - Edge features: [relation_type_onehot(3)]  — predation / pollination / symbiosis
  - 3-layer GAT（PyG GATConv 語意：add_self_loops、LeakyReLU(0.2)、
    edge_attr 的 self-loop 以 'mean' 填補）+ BatchNorm(eval) + ELU
  - global mean pool + max pool → MLP head
  - Output 1: eco_score  (0–100, regression)
  - Output 2: next_species logits (len=N_SPECIES, multi-class recommendation)
"""

import os
import pickle
import zipfile
import collections

import numpy as np

# ──────────────────────────────────────────────
# Species catalog (mirrors frontend CAT)
# ──────────────────────────────────────────────
SPECIES_IDS = [
    # plants
    "grass","flower","berry","tree","shrub","mushroom","wheat","cactus","lotus","seaweed",
    # herbivore
    "sheep","cow","rabbit","deer","horse","goat",
    # omnivore
    "cat","dog","chicken","pig","bee","butterfly","bird",
    # predator
    "fox","wolf","eagle","snake","owl",
    # aquatic
    "carp","salmon","frog","shrimp","turtle","duck","crab","snail",
    # terrain
    "pond","compost","birdhouse","stream","rockpile","fence",
]
N_SPECIES = len(SPECIES_IDS)
SPECIES_IDX = {s: i for i, s in enumerate(SPECIES_IDS)}

TROPHIC = {
    "grass":0,"flower":0,"berry":0,"tree":0,"shrub":0,"mushroom":0,"wheat":0,"cactus":0,"lotus":0,"seaweed":0,
    "sheep":1,"cow":1,"rabbit":1,"deer":1,"horse":1,"goat":1,
    "cat":1.5,"dog":1.5,"chicken":1.5,"pig":1.5,"bee":0.5,"butterfly":0.5,"bird":1.5,
    "fox":2,"wolf":2,"eagle":3,"snake":2,"owl":2.5,
    "carp":1,"salmon":1.5,"frog":1.5,"shrimp":1,"turtle":1.5,"duck":1.5,"crab":1,"snail":0.5,
    "pond":-1,"compost":-1,"birdhouse":-1,"stream":-1,"rockpile":-1,"fence":-1,
}
IS_WATER = {"lotus","seaweed","carp","salmon","frog","shrimp","turtle","duck","crab","snail"}
IS_TERRAIN = {"pond","compost","birdhouse","stream","rockpile","fence"}

# Predation edges (predator → prey)
PRED_EDGES = {
    "fox":["rabbit","chicken"],"wolf":["sheep","deer","rabbit"],"eagle":["rabbit","chicken","bird","frog"],
    "snake":["rabbit","frog","shrimp"],"owl":["rabbit","chicken","bird"],"salmon":["carp","shrimp","frog"],
    "frog":["bee","butterfly"],"bird":["bee","butterfly","berry"],
}
POLL_EDGES = {"bee":["flower","berry","lotus","wheat"],"butterfly":["flower","berry"]}
SYM_EDGES  = {
    "compost":["grass","flower","wheat","shrub","berry","tree"],
    "birdhouse":["bird","owl","eagle"],
    "stream":["frog","duck","carp","salmon"],
    "rockpile":["snake"],
    "fence":["sheep","cow","rabbit","deer"],
}

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "ecochain_gnn.pt")


def _find_s2v_path() -> str:
    """species2vec.pt 可能和 gnn.py 同層，或在上一層（專案根目錄）。"""
    for candidate_dir in [_HERE, os.path.dirname(_HERE)]:
        p = os.path.join(candidate_dir, "species2vec.pt")
        if os.path.exists(p):
            return p
    return os.path.join(_HERE, "species2vec.pt")   # 不存在時的佔位路徑

S2V_PATH = _find_s2v_path()


# ──────────────────────────────────────────────
# PyTorch .pt → numpy（不需要安裝 torch）
# ──────────────────────────────────────────────
_STORAGE_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


def _load_pt(path: str) -> dict:
    """
    讀取 torch.save() 產生的 zip 格式 checkpoint（state_dict 或簡單 dict），
    tensor 轉成 numpy array。只允許白名單內的型別（等同 torch.load(weights_only=True)）。
    """
    with zipfile.ZipFile(path) as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
        prefix = pkl_name[: -len("data.pkl")]

        def rebuild_tensor(storage, offset, size, stride, *_):
            if len(size) == 0:
                return storage[offset]
            item = storage.itemsize
            view = np.lib.stride_tricks.as_strided(
                storage[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)
            )
            return np.array(view)

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return rebuild_tensor
                if module == "torch" and name in _STORAGE_DTYPES:
                    return name
                raise pickle.UnpicklingError(f"Disallowed type in checkpoint: {module}.{name}")

            def persistent_load(self, pid):
                # ('storage', storage_type, key, location, numel)
                _, storage_type, key, _location, _numel = pid
                dtype = _STORAGE_DTYPES.get(storage_type, np.float32)
                return np.frombuffer(zf.read(f"{prefix}data/{key}"), dtype=dtype)

        with zf.open(pkl_name) as f:
            return _Unpickler(f).load()


# ──────────────────────────────────────────────
# Species2Vec embedding loader（lazy，只讀一次）
# ──────────────────────────────────────────────
_S2V_EMBEDDINGS: np.ndarray | None = None   # (N_SPECIES, 16)
_S2V_DIM: int = 0
_FORCE_HANDCRAFTED_FEATURES = False


def _load_s2v() -> tuple[np.ndarray | None, int]:
    global _S2V_EMBEDDINGS, _S2V_DIM
    if _S2V_EMBEDDINGS is not None:
        return _S2V_EMBEDDINGS, _S2V_DIM
    if not os.path.exists(S2V_PATH):
        return None, 0
    try:
        data = _load_pt(S2V_PATH)
        emb = np.asarray(data["embeddings"], dtype=np.float32)
        _S2V_EMBEDDINGS, _S2V_DIM = emb, emb.shape[1]
        print(f"[GNN] Species2Vec loaded: {emb.shape} from {S2V_PATH}")
        return emb, _S2V_DIM
    except Exception as e:
        print(f"[GNN] Warning: could not load species2vec.pt: {e}")
        return None, 0


def get_node_feature_dim() -> int:
    if _FORCE_HANDCRAFTED_FEATURES:
        return 5
    _, dim = _load_s2v()
    return dim + 1 if dim > 0 else 5


# ──────────────────────────────────────────────
# Graph construction（與訓練時的 build_graph 相同）
# ──────────────────────────────────────────────
def build_graph(species_counts: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    回傳 (x, edge_index, edge_attr)：
      x          : (n_nodes, feat_dim) float32
      edge_index : (2, n_edges) int64，[source, target]
      edge_attr  : (n_edges, 3) float32
    """
    emb_matrix, emb_dim = _load_s2v()
    use_s2v = (emb_matrix is not None) and not _FORCE_HANDCRAFTED_FEATURES
    feat_dim = (emb_dim + 1) if use_s2v else 5

    present = [s for s in species_counts if species_counts[s] > 0]
    if not present:
        return (np.zeros((1, feat_dim), np.float32),
                np.zeros((2, 0), np.int64),
                np.zeros((0, 3), np.float32))

    idx_map = {s: i for i, s in enumerate(present)}

    x_rows = []
    for s in present:
        cnt = np.log1p(species_counts.get(s, 1)) / 5.0
        if use_s2v:
            sp_idx = SPECIES_IDX.get(s)
            embed = emb_matrix[sp_idx] if sp_idx is not None else np.zeros(emb_dim, np.float32)
            x_rows.append(np.concatenate([embed, np.array([cnt], np.float32)]))
        else:
            tr = (TROPHIC.get(s, 0) + 1) / 4.0
            x_rows.append(np.array([tr, float(s in IS_WATER), float(s in IS_TERRAIN), cnt, 0.0],
                                   np.float32))
    x = np.stack(x_rows).astype(np.float32)

    src, dst, eattr = [], [], []
    def add_edge(a, b, etype):
        if a in idx_map and b in idx_map:
            src.append(idx_map[a]); dst.append(idx_map[b])
            oh = [0.0, 0.0, 0.0]; oh[etype] = 1.0
            eattr.append(oh)
    for pred, preys in PRED_EDGES.items():
        for prey in preys: add_edge(pred, prey, 0)
    for poll, plants in POLL_EDGES.items():
        for p in plants: add_edge(poll, p, 1)
    for fac, targets in SYM_EDGES.items():
        for t in targets: add_edge(fac, t, 2)

    if src:
        edge_index = np.array([src, dst], np.int64)
        edge_attr = np.array(eattr, np.float32)
        if not use_s2v:
            deg = np.bincount(edge_index[0], minlength=len(present)).astype(np.float32)
            x[:, 4] = deg / (deg.max() + 1e-6)
    else:
        edge_index = np.zeros((2, 0), np.int64)
        edge_attr = np.zeros((0, 3), np.float32)
    return x, edge_index, edge_attr


# ──────────────────────────────────────────────
# numpy layers
# ──────────────────────────────────────────────
def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def _relu(x):
    return np.maximum(x, 0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class _GATConv:
    """PyG GATConv 的推論版（eval 模式，dropout 不作用）。"""

    def __init__(self, sd: dict, prefix: str, heads: int, concat: bool):
        self.W = sd[f"{prefix}.lin.weight"]                 # (H*C, in)
        self.att_src = sd[f"{prefix}.att_src"][0]           # (H, C)
        self.att_dst = sd[f"{prefix}.att_dst"][0]           # (H, C)
        self.bias = sd.get(f"{prefix}.bias")
        self.W_edge = sd.get(f"{prefix}.lin_edge.weight")   # (H*C, edge_dim) or None
        self.att_edge = sd[f"{prefix}.att_edge"][0] if f"{prefix}.att_edge" in sd else None
        self.heads = heads
        self.out = self.att_src.shape[1]
        self.concat = concat

    def __call__(self, x, edge_index, edge_attr=None):
        n = x.shape[0]
        H, C = self.heads, self.out
        h = (x @ self.W.T).reshape(n, H, C)
        a_src = (h * self.att_src).sum(-1)                  # (n, H)
        a_dst = (h * self.att_dst).sum(-1)

        src, dst = edge_index
        keep = src != dst                                   # remove_self_loops
        src, dst = src[keep], dst[keep]
        if edge_attr is not None:
            edge_attr = edge_attr[keep]
        loops = np.arange(n, dtype=np.int64)

        if edge_attr is not None and self.W_edge is not None:
            # add_self_loops(fill_value='mean')：每個節點的 self-loop 特徵 = 其入邊特徵平均
            loop_attr = np.zeros((n, edge_attr.shape[1]), np.float32)
            np.add.at(loop_attr, dst, edge_attr)
            cnt = np.bincount(dst, minlength=n).astype(np.float32)
            loop_attr = loop_attr / np.maximum(cnt, 1)[:, None]
            edge_attr = np.concatenate([edge_attr, loop_attr], 0)
        else:
            edge_attr = None

        src = np.concatenate([src, loops])
        dst = np.concatenate([dst, loops])

        alpha = a_src[src] + a_dst[dst]                     # (E, H)
        if edge_attr is not None:
            e = (edge_attr @ self.W_edge.T).reshape(-1, H, C)
            alpha = alpha + (e * self.att_edge).sum(-1)
        alpha = np.where(alpha > 0, alpha, 0.2 * alpha)     # leaky_relu(0.2)

        # softmax over incoming edges of each target node
        amax = np.full((n, H), -np.inf, np.float32)
        np.maximum.at(amax, dst, alpha)
        alpha = np.exp(alpha - amax[dst])
        denom = np.zeros((n, H), np.float32)
        np.add.at(denom, dst, alpha)
        alpha = alpha / (denom[dst] + 1e-16)

        out = np.zeros((n, H, C), np.float32)
        np.add.at(out, dst, alpha[:, :, None] * h[src])
        out = out.reshape(n, H * C) if self.concat else out.mean(axis=1)
        if self.bias is not None:
            out = out + self.bias
        return out


class _BatchNorm:
    def __init__(self, sd: dict, prefix: str, eps: float = 1e-5):
        self.scale = sd[f"{prefix}.weight"] / np.sqrt(sd[f"{prefix}.running_var"] + eps)
        self.shift = sd[f"{prefix}.bias"] - sd[f"{prefix}.running_mean"] * self.scale

    def __call__(self, x):
        return x * self.scale + self.shift


class EcoGNN:
    """3-layer GAT + global pool → dual-head MLP（numpy 推論）。"""

    def __init__(self, state_dict: dict):
        sd = {k: np.asarray(v, dtype=np.float32) for k, v in state_dict.items()
              if not k.endswith("num_batches_tracked")}
        self.in_dim = sd["conv1.lin.weight"].shape[1]
        self.conv1 = _GATConv(sd, "conv1", heads=4, concat=True)
        self.conv2 = _GATConv(sd, "conv2", heads=4, concat=True)
        self.conv3 = _GATConv(sd, "conv3", heads=1, concat=False)
        self.bn1, self.bn2, self.bn3 = (_BatchNorm(sd, p) for p in ("bn1", "bn2", "bn3"))
        self.s0w, self.s0b = sd["score_head.0.weight"], sd["score_head.0.bias"]
        self.s3w, self.s3b = sd["score_head.3.weight"], sd["score_head.3.bias"]
        self.r0w, self.r0b = sd["rec_head.0.weight"], sd["rec_head.0.bias"]
        self.r3w, self.r3b = sd["rec_head.3.weight"], sd["rec_head.3.bias"]

    def __call__(self, x, edge_index, edge_attr):
        ea = edge_attr if (edge_attr.shape[0] > 0 and edge_index.shape[1] > 0) else None
        x1 = _elu(self.bn1(self.conv1(x, edge_index, ea)))
        x2 = _elu(self.bn2(self.conv2(x1, edge_index)))
        x3 = _elu(self.bn3(self.conv3(x2, edge_index)))
        g = np.concatenate([x3.mean(axis=0), x3.max(axis=0)])          # (128,)
        score = _sigmoid(_relu(g @ self.s0w.T + self.s0b) @ self.s3w.T + self.s3b)[0]
        rec = _relu(g @ self.r0w.T + self.r0b) @ self.r3w.T + self.r3b  # (N_SPECIES,)
        return float(score), rec


# ──────────────────────────────────────────────
# Inference helper (singleton)
# ──────────────────────────────────────────────
_model: EcoGNN | None = None


def get_model() -> EcoGNN:
    global _model, _FORCE_HANDCRAFTED_FEATURES
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"GNN weights not found at {MODEL_PATH}. Train locally and commit models/ecochain_gnn.pt."
            )
        model = EcoGNN(_load_pt(MODEL_PATH))
        in_dim = get_node_feature_dim()
        if model.in_dim != in_dim:
            # 舊模型（5 維手工特徵）vs 新模型（17 維 Species2Vec）
            print(f"[GNN] Checkpoint in_dim={model.in_dim} ≠ current in_dim={in_dim}")
            _FORCE_HANDCRAFTED_FEATURES = (model.in_dim == 5)
        _model = model
        print(f"[GNN] Loaded trained weights (in_dim={model.in_dim}) from {MODEL_PATH}")
    return _model


def predict(species_counts: dict) -> dict:
    """
    Input : { "grass": 3, "rabbit": 2 }
    Output: { "score": 72.4, "top_recommendations": ["fox","bee","pond", ...] }
    """
    model = get_model()
    x, edge_index, edge_attr = build_graph(species_counts)
    score_raw, logits = model(x, edge_index, edge_attr)

    score = round(max(5.0, min(100.0, score_raw * 100.0)), 1)

    masked = logits.astype(np.float32).copy()
    for s in species_counts:
        if s in SPECIES_IDX:
            masked[SPECIES_IDX[s]] -= 1000.0  # suppress present species

    top_idx = np.argsort(masked)[::-1][:5]
    return {
        "score": score,
        "top_recommendations": [SPECIES_IDS[i] for i in top_idx],
    }
