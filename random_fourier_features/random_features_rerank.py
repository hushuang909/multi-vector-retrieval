import pandas as pd
import numpy as np
import h5py
from tqdm import tqdm


def gaussian_kernel_similarity(query_emb, passage_emb, sigma=0.15):
    """
    计算高斯核相似度（向量化实现）
    输入：
        query_emb:   (m, 128) 的numpy数组
        passage_emb: (n, 128) 的numpy数组
        sigma:       高斯核参数
    返回：
        所有token对的高斯核相似度总和
    """
    if query_emb.size == 0 or passage_emb.size == 0:
        return 0.0

    # 使用矩阵运算优化距离计算
    q_sq = 1
    p_sq = 1
    dot_product = np.dot(query_emb, passage_emb.T)  # m x n

    # 计算欧氏距离平方
    dists = q_sq + p_sq - 2 * dot_product

    # 应用高斯核并求和
    similarity = np.sum(np.exp(-dists / sigma))

    return similarity


def main():
    # 配置路径
    input_parquet = "/home/hushuang/ir/msmarco/new embeddings(-2)/top1000_results_chamfer.parquet"
    # output_parquet = "/home/hushuang/ir/msmarco/top1000_results_rerank_sigma0.1.parquet"
    output_parquet = "/home/hushuang/ir/msmarco/new embeddings(-2)/top1000_results_rerank_sigma0.15_true_length.parquet"
    query_emb_path = "/home/hushuang/ir/msmarco/queries_dev_true_length-2.npz"
    # query_emb_path = "/home/hushuang/ir/msmarco/queries_dev.npy"
    passage_emb_path = "/home/hushuang/ir/msmarco/passages_embeddings_NoSymbols.h5"

    # 1. 读取原始排序数据
    print("Loading initial rankings...")
    df = pd.read_parquet(input_parquet)

    # 2. 加载query embeddings（允许变长序列）
    print("Loading query embeddings...")
    query_embeddings = np.load(query_emb_path)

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
            # query_emb = query_embeddings[qid_to_idx[qid]]  # (m, 128)

            scores = []
            for pid in group["pid"].astype(str):
                # 获取passage embedding切片
                meta = pid_to_meta.get(pid, (0, 0))
                start, end = meta

                # 读取passage所有token的embedding
                passage_emb = embeddings_dset[start+2 : end]

                # 计算高斯核相似度
                score = gaussian_kernel_similarity(query_emb, passage_emb)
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