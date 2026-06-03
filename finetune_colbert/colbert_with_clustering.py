import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List
from sklearn.cluster import AgglomerativeClustering

from colbert.modeling.colbert import ColBERT
from colbert.infra.config.config import ColBERTConfig


class ClusteredColBERT(ColBERT):
    """
    在 ColBERT 基础上提供 forward_dual():
      - Q 侧：同原版 query()
      - D 侧：BERT + linear 只跑一次，得到 D_raw
      - 从 D_raw 派生 D_cluster
      - 分别 score 得到 scores_raw 和 scores_cluster
    """

    def __init__(self, name='bert-base-uncased', cluster_colbert_config: Optional[ColBERTConfig] = None):
        super().__init__(name=name, colbert_config=cluster_colbert_config)

        defaults = {
            "cluster_enabled": True,
            "cluster_factor": 4,
            "cluster_min_tokens": 4,
            "cluster_linkage": "ward",
            "cluster_metric": "euclidean",
            "cluster_seed": 12345,
            # loss 权重（训练脚本里用）
            "lambda_cluster": 0.1,
        }
        for k, v in defaults.items():
            if not hasattr(self.colbert_config, k):
                setattr(self.colbert_config, k, v)

    # --------------------------
    # 1) 原始 doc：只做一次 BERT
    # --------------------------
    def doc_raw_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        keep_dims: str = "return_mask",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        复刻 ColBERT.doc() 的核心，但不做聚类：
          返回 D_raw, D_mask（bool，形状与原 ColBERT.doc(..., keep_dims='return_mask') 一致）
        注意：这里保持原行为：如果 use_gpu 则 D_raw half。
        """
        assert keep_dims == "return_mask", "doc_raw_tokens 仅用于内部，固定返回 (D, mask)."

        input_ids, attention_mask = input_ids.to(self.device), attention_mask.to(self.device)
        D = self.bert(input_ids, attention_mask=attention_mask)[0]  # (B,L,H)
        D = self.linear(D)                                          # (B,L,dim)

        mask = torch.tensor(self.mask(input_ids, skiplist=self.skiplist), device=self.device).unsqueeze(2).float()
        D = D * mask
        D = F.normalize(D, p=2, dim=2)

        if self.use_gpu:
            D = D.half()

        return D, mask.bool()

    # --------------------------
    # 2) 聚类：从 D_raw 派生 D_cluster
    # --------------------------
    @staticmethod
    def _sklearn_agglomerative_assignments(tokens: torch.Tensor, k: int, linkage: str, metric: str) -> torch.Tensor:
        x = tokens.detach().to("cpu", dtype=torch.float32).numpy()
        x = np.ascontiguousarray(x)

        if linkage == "ward" and metric != "euclidean":
            raise ValueError("AgglomerativeClustering: linkage='ward' requires metric='euclidean'.")

        try:
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage, metric=metric)
        except TypeError:
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage, affinity=metric)

        labels = model.fit_predict(x)  # (N,)
        return torch.from_numpy(labels).to(tokens.device, dtype=torch.long)

    @staticmethod
    def _centers_from_assignments(tokens: torch.Tensor, assignments: torch.Tensor, k: int) -> torch.Tensor:
        one_hot = F.one_hot(assignments, num_classes=k).to(tokens.dtype)  # (N,k)
        counts = one_hot.sum(0)                                           # (k,)
        counts_safe = counts.clamp_min(1.0)
        centers = (one_hot.T @ tokens) / counts_safe.unsqueeze(-1)        # (k,dim)
        empty = counts == 0
        if empty.any():
            centers = centers.clone()
            centers[empty] = tokens[0]
        return centers

    def doc_cluster_from_raw(
        self,
        D_raw: torch.Tensor,        # (B,L,dim) 可能是 half
        D_mask: torch.Tensor,       # (B,L,1) bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从原始 token 向量 D_raw 聚类得到:
          D_cluster: (B,Kmax,dim)
          D_cluster_mask: (B,Kmax,1) bool
        """
        B, L, dim = D_raw.shape
        mask_bool = D_mask.squeeze(-1)  # (B,L)

        linkage = getattr(self.colbert_config, "cluster_linkage", "ward")
        metric = getattr(self.colbert_config, "cluster_metric", "euclidean")
        factor = max(1.0, float(getattr(self.colbert_config, "cluster_factor", 4)))
        min_tokens = int(getattr(self.colbert_config, "cluster_min_tokens", 4))

        # 聚类计算用 fp32 稳定，但最终返回保持与 D_raw 相同 dtype（half 更快）
        raw_dtype = D_raw.dtype
        D_float = D_raw.float() if raw_dtype == torch.float16 else D_raw

        clustered_list: List[torch.Tensor] = []
        max_k = 0

        for b in range(B):
            valid = mask_bool[b]           # (L,)
            doc_tokens = D_float[b][valid] # (N,dim)
            N = doc_tokens.size(0)

            if N == 0:
                centers = doc_tokens  # (0,dim)
            elif N < min_tokens:
                # token 少：直接不聚类，保留原 tokens（强烈建议打开这个分支）
                centers = doc_tokens
            else:
                k_eff = max(1, int(N // factor))
                assignments = self._sklearn_agglomerative_assignments(doc_tokens, k_eff, linkage, metric)
                centers = self._centers_from_assignments(doc_tokens, assignments, k_eff)

            centers = F.normalize(centers, p=2, dim=-1)
            clustered_list.append(centers)
            max_k = max(max_k, centers.size(0))

        if max_k == 0:
            D_cluster = torch.zeros(B, 0, dim, device=D_raw.device, dtype=D_float.dtype)
            M_cluster = torch.zeros(B, 0, 1, device=D_raw.device, dtype=torch.bool)
        else:
            D_cluster = torch.zeros(B, max_k, dim, device=D_raw.device, dtype=D_float.dtype)
            M_cluster = torch.zeros(B, max_k, 1, device=D_raw.device, dtype=torch.bool)

            for b in range(B):
                k_b = clustered_list[b].size(0)
                if k_b > 0:
                    D_cluster[b, :k_b] = clustered_list[b]
                    M_cluster[b, :k_b, 0] = True

        if raw_dtype == torch.float16:
            D_cluster = D_cluster.half()

        return D_cluster, M_cluster

    # --------------------------
    # 3) Dual forward：一次 BERT doc，输出两套 scores
    # --------------------------
    def forward_dual(self, Q, D):
        """
        输入与原 forward 完全一致：
          Q = (Q_input_ids, Q_attention_mask)
          D = (D_input_ids, D_attention_mask)

        返回:
          scores_raw, scores_cluster
        形状都与原 forward 的 scores 完全一致。
        """
        Q_emb = self.query(*Q)

        # doc：只跑一次 BERT 得到 raw tokens
        D_raw, D_mask = self.doc_raw_tokens(*D, keep_dims="return_mask")

        # 复制 query（与原 forward 一致）
        Q_dup = Q_emb.repeat_interleave(self.colbert_config.nway, dim=0).contiguous()

        # raw 分数（完全等价于原 forward 在 cluster_enabled=False 时）
        scores_raw = self.score(Q_dup, D_raw, D_mask)

        # clustered 分数（从 raw 派生）
        D_cluster, D_cluster_mask = self.doc_cluster_from_raw(D_raw, D_mask)
        scores_cluster = self.score(Q_dup, D_cluster, D_cluster_mask)

        if self.colbert_config.use_ib_negatives:
            # IB loss 用哪套 D？
            # 建议：默认用 raw（更稳定）；你也可以两套都算再加权。
            ib_loss = self.compute_ib_loss(Q_emb, D_raw, D_mask)
            return scores_raw, scores_cluster, ib_loss

        return scores_raw, scores_cluster