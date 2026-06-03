# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import h5py
import numpy as np
import torch
import csv
import pandas as pd
from tqdm import tqdm
from colbert.infra import ColBERTConfig
from colbert.modeling.checkpoint import Checkpoint


# ckpt = Checkpoint("colbert-ir/colbertv2.0", colbert_config=ColBERTConfig())
class SafeCheckpoint(Checkpoint):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 确保父类ColBERT存在skiplist属性
        if not hasattr(self, 'skiplist'):
            self.skiplist = {}


class ColBERTPassagesEncoder:
    def __init__(self):
        # config = ColBERTConfig(mask_punctuation=False)
        # self.model = SafeCheckpoint(
        #     "/home/hushuang/.cache/huggingface/hub/models--colbert-ir--colbertv2.0/snapshots/c1e84128e85ef755c096a95bdb06b47793b13acf/",
        #     colbert_config=config)
        self.model = Checkpoint("/home/hushuang/.cache/huggingface/hub/models--colbert-ir--colbertv2.0/snapshots/c1e84128e85ef755c096a95bdb06b47793b13acf/", colbert_config=ColBERTConfig())
    def encode_passages(self, input_tsv, output_h5, dim=128, batch_size=1024, model_bsize=128, pool_factor=1):
        with h5py.File(output_h5, 'w') as h5_file:
            # 初始化数据集
            vector_dim = dim
            vectors_dset = h5_file.create_dataset(
                'embeddings',
                shape=(0, vector_dim),
                maxshape=(None, vector_dim),
                chunks=True,
                # chunks=(100, 128),
                dtype='float32'
            )
            # 元数据：存储doc_id和起止位置
            meta_dtype = np.dtype([
                ('passage_id', h5py.special_dtype(vlen=str)),
                ('start', 'i8'),
                ('end', 'i8')
            ])
            meta_dset = h5_file.create_dataset('metadata', (0,), maxshape=(None,), dtype=meta_dtype)

            global_offset = 0  # 跟踪总向量数

            with open(input_tsv, 'r') as infile:
                reader = csv.reader(infile, delimiter='\t')
                passage_batch, id_batch = [], []

                for row in tqdm(reader, desc="Processing TSV"):
                    passage_id, passage = row[0], row[1]
                    passage_batch.append(passage)
                    id_batch.append(passage_id)

                    if len(passage_batch) == batch_size:
                        self.process_batch(
                            passage_batch, id_batch, vectors_dset, meta_dset,
                            global_offset, model_bsize, pool_factor
                        )
                        global_offset = vectors_dset.shape[0]
                        passage_batch, id_batch = [], []

                # 处理剩余文档
                if passage_batch:
                    self.process_batch(
                        passage_batch, id_batch, vectors_dset, meta_dset,
                        global_offset, model_bsize, pool_factor
                    )

    def process_batch(self, docs, ids, vectors_dset, meta_dset, global_offset, model_bsize, pool_factor):
        # 生成编码
        with torch.no_grad():
            result = self.model.docFromText(
                docs=docs,
                bsize=model_bsize,
                keep_dims='flatten',
                pool_factor=pool_factor,
                showprogress=True
            )
        D, doclens = result[0], result[1]
        D_np = D.cpu().numpy()

        # 写入向量
        current_vectors = D_np.shape[0]
        vectors_dset.resize(vectors_dset.shape[0] + current_vectors, axis=0)
        vectors_dset[-current_vectors:] = D_np

        # 构建元数据
        meta_data = []
        current_start = global_offset
        for passage_id, num_vecs in zip(ids, doclens):
            end = current_start + num_vecs
            meta_data.append((passage_id, current_start, end))
            current_start = end

        # 写入元数据
        meta_dset.resize(meta_dset.shape[0] + len(meta_data), axis=0)
        meta_dset[-len(meta_data):] = np.array(meta_data, dtype=meta_dset.dtype)


class ColBERTQueriesEncoder:
    def __init__(self):
        config = ColBERTConfig(mask_punctuation=False)
        self.model = SafeCheckpoint(
            "/home/hushuang/.cache/huggingface/hub/models--colbert-ir--colbertv2.0/snapshots/c1e84128e85ef755c096a95bdb06b47793b13acf/",
            colbert_config=config)

    def encode_queries(self, input_tsv, output_path, bsize=4096):
        # 读取 TSV 文件（无表头）
        df = pd.read_csv(input_tsv, sep="\t", header=None)  # 假设文件无列名

        # 提取第二列（索引为1）并转为列表
        query_list = df[1].tolist()

        # 查看结果
        print(f"文本数量: {len(query_list)}")
        print("示例内容:")
        for text in query_list[:3]:  # 打印前3个文本
            print(f"- {text}")

        # query_emb = self.model.queryFromText(queries=query_list, bsize=bsize, full_length_search=True).squeeze(0).cpu().numpy()
        # np.save(output_path, query_emb)

        arrays = []
        for query in query_list:
            query = [query]
            query_emb = self.model.queryFromText(queries=query, full_length_search=True).squeeze(0).cpu().numpy()
            arrays.append(query_emb)

        np.savez(output_path, *arrays)

        print(len(arrays))


# 使用示例
if __name__ == "__main__":
    # 强制设置默认设备
    torch.cuda.set_device(1)
    passage_encoder = ColBERTPassagesEncoder()
    passage_encoder.encode_passages(
        input_tsv="/home/hushuang/ir/msmarco/passages.tsv",
        output_h5="/home/hushuang/ir/msmarco/passages_embeddings_NoSymbols.h5",
        batch_size=61440,
        model_bsize=6144,
        pool_factor=1
    )

    # query_encoder = ColBERTQueriesEncoder()
    # query_encoder.encode_queries(
    #     input_tsv="/home/hushuang/ir/msmarco/queries_dev.tsv",
    #     output_path="/home/hushuang/ir/msmarco/queries_dev.npy"
    # )

    # query_encoder = ColBERTQueriesEncoder()
    # query_encoder.encode_queries(
    #     input_tsv="/home/hushuang/ir/msmarco/queries_dev.tsv",
    #     output_path="/home/hushuang/ir/msmarco/queries_dev_true_length.npz"
    # )