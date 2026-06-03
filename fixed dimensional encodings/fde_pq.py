import h5py
import numpy as np
import faiss
from tqdm import tqdm

# 配置参数
h5_path = "/home/hushuang/ir/msmarco/passage_fdes_10240_new_chunks.h5"
dataset_name = "fdes"
sample_size = 100000  # 采样量
d = 10240  # 原始维度 (根据实际数据调整)
M = 1280  # 子空间数 (PQ参数)
nbits = 8  # 每子空间比特数 (2^nbits = 聚类中心数)
output_index = "/home/hushuang/ir/msmarco/pq_index_fde_10240.faiss"


def faiss_pq_training():
    # 步骤1: 随机采样数据
    with h5py.File(h5_path, 'r') as f:
        dset = f[dataset_name]
        total = len(dset)
        indices = np.random.choice(range(total), sample_size, replace=False)
        indices.sort()

        # 分块加载采样数据
        sample_data = np.zeros((sample_size, d), dtype='float32')
        batch_size = 10000
        for i in tqdm(range(0, sample_size, batch_size)):
            batch_indices = indices[i:i + batch_size]
            sample_data[i:i + batch_size] = dset[batch_indices]

    # 步骤2: 创建FAISS PQ索引
    index = faiss.IndexPQ(d, M, nbits)

    # 步骤3: 训练PQ码本
    print("Training PQ with FAISS...")
    index.train(sample_data)  # FAISS自动处理训练过程

    # 步骤4: 保存索引（包含训练好的PQ码本）
    faiss.write_index(index, output_index)
    print(f"PQ index saved to {output_index}")


def pq_encode_hdf5():
    # 加载训练好的PQ索引
    index = faiss.read_index(output_index)

    # 创建输出文件
    with h5py.File("pq_codes.h5", 'w') as h5out:
        codes_dset = h5out.create_dataset("codes",
                                          shape=(8_800_000, M),
                                          dtype='uint8')

        # 分块编码整个数据集
        with h5py.File(h5_path, 'r') as h5in:
            dset = h5in[dataset_name]
            batch_size = 10000
            for i in tqdm(range(0, len(dset), batch_size)):
                batch_data = dset[i:i + batch_size].astype('float32')
                codes = index.pq.compute_codes(batch_data)
                codes_dset[i:i + batch_size] = codes


if __name__ == "__main__":
    faiss_pq_training()  # 训练阶段
    pq_encode_hdf5()  # 编码阶段