import h5py
import numpy as np
import torch
import gc
from tqdm import tqdm
import os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class StreamChamferRetriever:
    def __init__(self, h5_path, num_blocks=3):
        self.h5_path = h5_path
        self.num_blocks = num_blocks

        with h5py.File(h5_path, 'r') as h5:
            self.metadata = h5['metadata'][:]
            self.passage_ids = [s.decode('utf-8') for s in self.metadata['passage_id']]
            self.total_passages = len(self.metadata)

        self.block_bounds = np.linspace(0, self.total_passages, num_blocks + 1, dtype=int)

    def process_block(self, block_idx, query_emb):
        """处理单个数据块，支持批量查询"""
        block_start = self.block_bounds[block_idx]
        block_end = self.block_bounds[block_idx + 1]
        n_queries = query_emb.shape[0]

        # 初始化三维分数矩阵 (查询数 × 段落数)
        block_scores = np.zeros((n_queries, block_end - block_start), dtype=np.float32)

        with h5py.File(self.h5_path, 'r') as h5:
            # 获取当前块的embedding范围
            emb_start = self.metadata['start'][block_start]
            emb_end = self.metadata['end'][block_end - 1]

            # 内存映射加载
            embeddings = h5['embeddings'][emb_start:emb_end]
            embeddings_tensor = torch.from_numpy(embeddings).float()

            # 批量相似度计算
            Q = torch.from_numpy(query_emb).float()  # (n_queries, 32, 128)
            n_queries, n_tokens, emb_dim = Q.shape
            Q_reshaped = Q.view(-1, emb_dim)  # (n_queries*32, 128)

            # 全量矩阵乘法
            with torch.no_grad():
                similarity = torch.mm(Q_reshaped, embeddings_tensor.T)  # (n_queries*32, total_tokens)
                similarity = similarity.view(n_queries, n_tokens, -1)  # (n_queries, 32, total_tokens)

            # 逐段落计算
            for local_idx in tqdm(range(block_start, block_end),
                                  desc=f"Block {block_idx + 1}"):
                global_idx = local_idx - block_start
                ps = self.metadata['start'][local_idx] - emb_start
                pe = self.metadata['end'][local_idx] - emb_start

                # 提取段落相似度并计算分数
                # passage_sim = similarity[:, :, ps:pe]
                passage_sim = similarity[:, :, ps+2 : pe]
                max_scores = passage_sim.max(dim=2).values  # (n_queries, 32)
                block_scores[:, global_idx] = max_scores.sum(dim=1).cpu().numpy()

            del embeddings_tensor, similarity
            gc.collect()

        return block_scores

    # def query(self, query_emb, top_k=10):
    #     """批量查询入口"""
    #     n_queries = query_emb.shape[0]
    #     mem_shape = (n_queries, self.total_passages)
    #     mem_buffer = np.empty(mem_shape, dtype=np.float32)
    #
    #     # 分块处理
    #     results = []
    #     for block_idx in range(self.num_blocks):
    #         block_scores = self.process_block(block_idx, query_emb)
    #         block_start = self.block_bounds[block_idx]
    #         block_end = self.block_bounds[block_idx + 1]
    #         mem_buffer[:, block_start:block_end] = block_scores
    #         del block_scores
    #
    #     for i in range(n_queries):
    #         scores = mem_buffer[i]
    #         # 使用argpartition替代完全排序（网页3的索引优化）
    #         partition_idx = np.argpartition(scores, -top_k)[-top_k:]
    #         sorted_idx = partition_idx[np.argsort(scores[partition_idx])[::-1]]
    #         results.append([(self.passage_ids[idx], scores[idx]) for idx in sorted_idx])
    #
    #     return results

    def query(self, query_emb, top_k=10):
        """批量查询入口"""
        n_queries = query_emb.shape[0]
        all_scores = np.zeros((n_queries, self.total_passages), dtype=np.float32)

        # 分块处理
        temp_files = []
        for block_idx in range(self.num_blocks):
            block_scores = self.process_block(block_idx, query_emb)

            temp_file = f"block_{block_idx}_scores.npy"
            np.save(temp_file, block_scores)
            temp_files.append(temp_file)

            del block_scores
            gc.collect()

        # 合并结果
        for block_idx, temp_file in enumerate(temp_files):
            scores = np.load(temp_file)
            block_start = self.block_bounds[block_idx]
            block_end = self.block_bounds[block_idx + 1]
            all_scores[:, block_start:block_end] = scores
            os.remove(temp_file)

        # 为每个查询获取Top-K
        results = []
        for i in range(n_queries):
            scores = all_scores[i]
            indices = np.argpartition(scores, -top_k)[-top_k:]
            indices = indices[np.argsort(scores[indices])[::-1]]
            results.append([(self.passage_ids[idx], scores[idx]) for idx in indices])

        del all_scores
        gc.collect()

        return results

    #计算并保存top1000
    def save_top_k(self, query_emb, output_path, query_id_list, top_k=1000, batch_size=100):
        # 准备DataFrame存储结构
        schema = pa.schema([
            ('qid', pa.int32()),
            ('rank', pa.int16()),
            ('pid', pa.string()),
            ('score', pa.float32())
        ])

        writer = pq.ParquetWriter(
            output_path,
            schema,
            compression='BROTLI',
            flavor='spark'
        )

        total_queries = query_emb.shape[0]
        try:
            for batch_start in tqdm(range(4000, 5500, batch_size),
                                    desc="Processing Queries", unit="batch"):
                batch_end = min(batch_start + batch_size, total_queries)

                # 加载批次数据（确保可写）
                batch_query = np.array(query_emb[batch_start:batch_end]).copy()

                # 执行检索
                batch_results = self.query(batch_query, top_k=top_k)

                # 构建批次数据
                batch_data = {
                    'qid': [],
                    'rank': [],
                    'pid': [],
                    'score': []
                }

                for batch_idx, results in enumerate(batch_results):
                    qid = query_id_list[batch_start + batch_idx]
                    for rank, (pid, score) in enumerate(results):
                        batch_data['qid'].append(qid)
                        batch_data['rank'].append(rank + 1)
                        batch_data['pid'].append(pid)
                        batch_data['score'].append(float(score))

                # 转换为Arrow Table并写入
                table = pa.Table.from_pydict(batch_data, schema=schema)
                writer.write_table(table)

                # 手动内存清理
                del batch_query, batch_results, table, batch_data
                gc.collect()

        finally:
            writer.close()


    def compute_recall(self, top_k=100):
        pass


# 使用示例
if __name__ == "__main__":
    import logging

    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler('/home/hushuang/ir/msmarco/debug.log'),
            logging.StreamHandler()
        ]
    )
    retriever = StreamChamferRetriever("/home/hushuang/ir/msmarco/passages_embeddings_NoSymbols.h5", num_blocks=100)

    query_emb = np.load("/home/hushuang/ir/msmarco/queries_dev_true_length-2_padding_zero.npy", mmap_mode="r")
    df = pd.read_csv("/home/hushuang/ir/msmarco/queries_dev.tsv", sep="\t", header=None)
    query_ids = df[0].tolist()
    # results = retriever.query(query_emb, top_k=1000)
    retriever.save_top_k(query_emb=query_emb,
                         output_path="/home/hushuang/ir/msmarco/new embeddings(-2)/top1000_results_q4000-q65500.parquet",
                         query_id_list=query_ids,
                         top_k=1000,
                         batch_size=200
                         )

