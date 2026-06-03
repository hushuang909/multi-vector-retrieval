import time
import h5py
import numpy as np
import torch
import gc
from tqdm import tqdm
import pandas as pd
import multiprocessing
from functools import partial


class StreamFdeRetriever:
    def __init__(self, h5_path_passages, num_blocks=3, num_workers=4):
        self.h5_path = h5_path_passages
        self.num_blocks = num_blocks
        self.num_workers = num_workers  # 并行工作进程数

        with h5py.File(h5_path_passages, 'r') as h5_p:
            self.metadata = h5_p['metadata'][:]
            self.passage_ids = [s.decode('utf-8') for s in self.metadata['passage_id']]
            self.total_passages = len(self.metadata)

        self.block_bounds = np.linspace(0, self.total_passages, num_blocks + 1, dtype=int)

    @staticmethod
    def process_block_parallel(h5_path, block_start, block_end, query_emb, top_k):
        """并行处理单个块的静态方法"""
        with h5py.File(h5_path, 'r') as h5:
            embeddings = h5['fdes'][block_start:block_end]

        embeddings_tensor = torch.from_numpy(embeddings).float()
        Q = torch.from_numpy(query_emb).float()

        with torch.no_grad():
            block_scores = torch.mm(Q, embeddings_tensor.T)

        top_scores, top_indices = torch.topk(block_scores, k=top_k, dim=1)
        top_indices_global = top_indices + block_start

        return (
            top_scores.cpu().numpy(),
            top_indices_global.cpu().numpy()
        )

    def query(self, query_emb, top_k=10):
        """批量查询入口，使用多进程并行处理"""
        n_queries = query_emb.shape[0]
        all_scores = [[] for _ in range(n_queries)]
        all_indices = [[] for _ in range(n_queries)]

        # 生成任务参数列表
        block_params = []
        for block_idx in range(self.num_blocks):
            block_start = self.block_bounds[block_idx]
            block_end = self.block_bounds[block_idx + 1]
            block_params.append((
                self.h5_path,
                block_start,
                block_end,
                query_emb,
                top_k
            ))

        # 创建进程池并行处理
        with multiprocessing.Pool(processes=self.num_workers) as pool:
            results = list(tqdm(
                pool.starmap(self.process_block_parallel, block_params),
                total=len(block_params),
                desc="Parallel Processing Blocks"
            ))

        # 收集结果
        for block_scores, block_indices in results:
            for i in range(n_queries):
                all_scores[i].append(block_scores[i])
                all_indices[i].append(block_indices[i])

        # 合并结果并获取最终top-k
        results = []
        for i in tqdm(range(n_queries), desc="Final sorting"):
            scores = np.concatenate(all_scores[i])
            indices = np.concatenate(all_indices[i])

            if len(scores) > top_k:
                partition_idx = np.argpartition(-scores, top_k)[:top_k]
                top_partition = scores[partition_idx]
                sorted_idx = partition_idx[np.argsort(-top_partition)]
            else:
                sorted_idx = np.argsort(-scores)

            final_indices = indices[sorted_idx[:top_k]]
            final_scores = scores[sorted_idx[:top_k]]
            results.append([(self.passage_ids[idx], final_scores[j]) for j, idx in enumerate(final_indices)])

        return results

    def compute_top_k(self, h5_path_queries, output_path, batch_size, query_id_list, top_k=1000):
        # 与原代码保持一致
        with h5py.File(h5_path_queries, 'r') as h5:
            query_embeddings = h5['fdes']
            total_queries = query_embeddings.shape[0]
            data = []
            for batch_start in tqdm(range(0, total_queries, batch_size), desc="Processing queries", unit="batch"):
                batch_end = min(batch_start + batch_size, total_queries)
                batch_query = np.array(query_embeddings[batch_start:batch_end])
                batch_results = self.query(batch_query, top_k=top_k)

                for idx_in_batch, results in enumerate(batch_results):
                    qid = query_id_list[batch_start + idx_in_batch]
                    for rank, (pid, score) in enumerate(results):
                        data.append({
                            'qid': qid,
                            'pid': pid,
                            'rank': rank + 1,
                            'score': score
                        })

                del batch_query, batch_results
                gc.collect()

        df_rank = pd.DataFrame(data)
        df_rank.to_parquet(output_path, index=False)


if __name__ == "__main__":
    retriever = StreamFdeRetriever(
        h5_path_passages="/home/hushuang/ir/msmarco/passage_fdes_10240_new_chunks.h5",
        num_blocks=20,
        num_workers=8  # 根据CPU核心数调整
    )
    df = pd.read_csv("/home/hushuang/ir/msmarco/queries_dev.tsv", sep="\t", header=None)
    query_ids = df[0].tolist()
    retriever.compute_top_k(
        h5_path_queries="/home/hushuang/ir/msmarco/query_dev_fdes_10240.h5",
        output_path="/home/hushuang/ir/msmarco/top1000_results_fde_10240_v3.0.parquet",
        query_id_list=query_ids,
        top_k=1000,
        batch_size=2000
    )