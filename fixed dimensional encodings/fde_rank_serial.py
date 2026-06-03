import time
import h5py
import numpy as np
import torch
import gc
from tqdm import tqdm
import pandas as pd


class StreamFdeRetriever:
    def __init__(self, h5_path_passages, num_blocks=3):
        self.h5_path = h5_path_passages
        self.num_blocks = num_blocks

        with h5py.File(h5_path_passages, 'r') as h5_p:
            self.metadata = h5_p['metadata'][:]
            self.passage_ids = [s.decode('utf-8') for s in self.metadata['passage_id']]
            self.total_passages = len(self.metadata)

        self.block_bounds = np.linspace(0, self.total_passages, num_blocks + 1, dtype=int)

    def process_block(self, block_idx, query_emb, top_k):
        """处理单个数据块并返回每个查询的top-k得分及全局索引"""
        block_start = self.block_bounds[block_idx]
        block_end = self.block_bounds[block_idx + 1]

        with h5py.File(self.h5_path, 'r') as h5:
            time1 = time.time()
            embeddings = h5['fdes'][block_start:block_end]
            time2 = time.time()
            print(f"read passage embeddings:{time2 - time1:.2f}s")
            embeddings_tensor = torch.from_numpy(embeddings).float()
            time3 = time.time()
            print(f"from numpy to tensor:{time3 - time2:.2f}s")
        Q = torch.from_numpy(query_emb).float()
        time4 = time.time()
        with torch.no_grad():
            block_scores = torch.mm(Q, embeddings_tensor.T)  # (n_queries, block_size)
        time5 = time.time()
        print(f"compute time:{time5 - time4:.2f}s")

        # 获取每个查询的top-k得分和索引
        top_scores, top_indices = torch.topk(block_scores, k=top_k, dim=1)
        top_indices_global = top_indices + block_start
        time6 = time.time()
        print(f"sort time:{time6 - time5:.2f}s")

        # 转换为numpy数组
        top_scores_np = top_scores.cpu().numpy()
        top_indices_global_np = top_indices_global.cpu().numpy()

        del embeddings_tensor, Q, block_scores, top_scores, top_indices
        gc.collect()

        return top_scores_np, top_indices_global_np

    def query(self, query_emb, top_k=10):
        """批量查询入口，优化内存使用"""
        n_queries = query_emb.shape[0]
        # 初始化每个查询的候选列表
        all_scores = [[] for _ in range(n_queries)]
        all_indices = [[] for _ in range(n_queries)]

        process_bar = tqdm(range(self.num_blocks), desc="Processing blocks")
        for block_idx in process_bar:
            block_scores, block_indices = self.process_block(block_idx, query_emb, top_k)
            time7 = time.time()
            for i in range(n_queries):
                all_scores[i].append(block_scores[i])
                all_indices[i].append(block_indices[i])
            del block_scores, block_indices
            gc.collect()
            time8 = time.time()
            print(f"append time:{time8 - time7:.2f}s")

        # 合并结果并获取最终top-k
        results = []
        for i in tqdm(range(n_queries), desc="Final sorting"):
            scores = np.concatenate(all_scores[i])
            indices = np.concatenate(all_indices[i])
            # 使用堆结构维护top-k
            if len(scores) > top_k:
                # 使用argpartition优化
                partition_idx = np.argpartition(-scores, top_k)[:top_k]
                top_partition = scores[partition_idx]
                sorted_idx = partition_idx[np.argsort(-top_partition)]
            else:
                sorted_idx = np.argsort(-scores)
            # 获取最终结果
            final_indices = indices[sorted_idx[:top_k]]
            final_scores = scores[sorted_idx[:top_k]]
            results.append([(self.passage_ids[idx], final_scores[j]) for j, idx in enumerate(final_indices)])

        return results

    def compute_top_k(self, h5_path_queries, output_path, batch_size, query_id_list, top_k=1000):
        with h5py.File(h5_path_queries, 'r') as h5:
            query_embeddings = h5['fdes']
            total_queries = query_embeddings.shape[0]
            data = []
            for batch_start in tqdm(range(0, total_queries, batch_size), desc="Processing queries", unit="batch"):
                batch_end = min(batch_start + batch_size, total_queries)
                batch_query = np.array(query_embeddings[batch_start:batch_end])
                batch_results = self.query(batch_query, top_k=top_k)
                # 收集结果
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

        # 保存结果
        df_rank = pd.DataFrame(data)
        df_rank.to_parquet(output_path, index=False)

if __name__ == "__main__":
    retriever = StreamFdeRetriever(
        h5_path_passages="/home/hushuang/ir/msmarco/passage_fdes_10240_new_chunks.h5",
        num_blocks=20
    )
    df = pd.read_csv("/home/hushuang/ir/msmarco/queries_dev.tsv", sep="\t", header=None)
    query_ids = df[0].tolist()
    retriever.compute_top_k(
        h5_path_queries="/home/hushuang/ir/msmarco/query_dev_fdes_10240.h5",
        output_path="/home/hushuang/ir/msmarco/top1000_results_fde_10240_v2.0.parquet",
        query_id_list=query_ids,
        top_k=1000,
        batch_size=2000
    )