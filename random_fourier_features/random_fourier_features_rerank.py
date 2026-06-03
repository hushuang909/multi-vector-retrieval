import pandas as pd
import numpy as np
import h5py
from tqdm import tqdm

class RFFGenerator:
    def __init__(self, gamma, input_dim=128):
        self.gamma = gamma
        self.input_dim = input_dim
        self.w = None
        self.b = None

    def init_params(self, D):
        """一次性生成共享的随机参数"""
        np.random.seed(5)
        self.w = np.random.normal(0, np.sqrt(2 * self.gamma), (D, self.input_dim))
        self.b = np.random.uniform(-np.pi, np.pi, D)

    def transform(self, x):
        """转换输入矩阵"""
        projections = np.dot(x, self.w.T) + self.b
        return np.sqrt(2.0 / self.w.shape[0]) * np.cos(projections)


def main():
    # 配置路径
    input_parquet = "/home/hushuang/ir/msmarco/new embeddings(-2)/top1000_results_chamfer.parquet"
    output_parquet = "/home/hushuang/ir/msmarco/random fourier features/top1000_results_rerank_gamma10_D3000_true_length.parquet"
    query_emb_path = "/home/hushuang/ir/msmarco/queries_dev_true_length-2.npz"
    passage_emb_path = "/home/hushuang/ir/msmarco/passages_embeddings_NoSymbols.h5"

    # 1. 读取原始排序数据
    print("Loading initial rankings...")
    df = pd.read_parquet(input_parquet)

    # 2. 加载query embeddings（允许变长序列）
    print("Loading query embeddings...")
    query_embeddings = np.load(query_emb_path)

    gamma = 10

    # 初始化RFF参数 (只需一次)
    rff_gen = RFFGenerator(gamma=gamma)
    rff_gen.init_params(3000)  # 为每个D值初始化参数

    # 验证数据一致性
    unique_qids = df["qid"].unique()
    assert len(unique_qids) == len(query_embeddings), "Query数量不匹配"
    qid_to_idx = {qid: idx for idx, qid in enumerate(unique_qids)}

    # 3. 预加载passage元数据
    print("Preloading passage metadata...")
    with h5py.File(passage_emb_path, "r") as h5_file:
        meta_dset = h5_file["metadata"]
        pid_to_meta = {
            meta["passage_id"].decode(): (int(meta["start"]), int(meta["end"]))
            for meta in meta_dset[:]
        }

    # 4. 重新排序处理
    final_records = []

    with h5py.File(passage_emb_path, "r") as h5_file:
        embeddings_dset = h5_file["embeddings"]

        # 按query分组处理
        for qid, group in tqdm(
                df.groupby("qid", sort=False),
                total=len(unique_qids),
                desc="Processing queries"
        ):
            # 获取当前query的所有token embedding
            query_emb = query_embeddings[query_embeddings.files[qid_to_idx[qid]]]  # (m, 128)
            query_emb_rff = rff_gen.transform(query_emb)

            scores = []
            for pid in group["pid"].astype(str):
                # 获取passage embedding切片
                meta = pid_to_meta.get(pid, (0, 0))
                start, end = meta

                # 读取passage所有token的embedding
                passage_emb = embeddings_dset[start+2 : end]
                passage_emb_rff = rff_gen.transform(passage_emb)

                # 计算高斯核相似度
                score = np.sum(np.dot(query_emb_rff, passage_emb_rff.T))
                scores.append(score)

            # 重新排序
            sorted_group = group.assign(score=scores).sort_values(
                "score", ascending=False
            ).reset_index(drop=True)
            sorted_group["rank"] = sorted_group.index + 1

            final_records.append(sorted_group[["qid", "rank", "pid", "score"]])

    # 5. 保存最终结果
    print("Saving reranked results...")
    pd.concat(final_records).to_parquet(output_parquet, index=False)


if __name__ == "__main__":
    main()