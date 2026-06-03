import pandas as pd
import numpy as np


def compute_recall_pandas(recall_levels):
    # 1. 读取召回结果文件
    print("读取召回结果文件...")
    results_df = pd.read_parquet('/home/hushuang/ir/msmarco/token pooling/top1000_results_half_q&d_pooling_4.parquet')
    print(f"召回结果包含 {len(results_df)} 行")

    # 获取存在的查询ID
    available_qids = set(results_df['qid'].astype(str).unique())
    print(f"召回结果中包含 {len(available_qids)} 个唯一查询ID")

    # 2. 读取qrels文件
    print("读取qrels文件...")
    qrels_df = pd.read_csv(
        '/home/hushuang/ir/msmarco/qrels/dev.tsv',
        sep='\t',
        names=['query_id', 'doc_id', 'relevance'],  # 直接定义列名
        header=0,  # 指定第一行是表头
        dtype={'query_id': str, 'doc_id': str, 'relevance': int},
        encoding='utf-8'
    )
    print(f"qrels包含 {len(qrels_df)} 行")

    # 3. 过滤qrels：只保留有召回结果的query_id
    print("过滤qrels...")
    original_count = len(qrels_df)
    qrels_df = qrels_df[qrels_df['query_id'].isin(available_qids)]
    filtered_count = len(qrels_df)
    print(f"过滤后保留 {filtered_count} 行 (过滤掉 {original_count - filtered_count} 行)")

    # 4. 准备召回结果数据
    run_df = results_df.copy()
    run_df['query_id'] = run_df['qid'].astype(str)
    run_df['doc_id'] = run_df['pid'].astype(str)

    # 5. 计算每个查询的总相关文档数
    total_relevant = qrels_df.groupby('query_id')['doc_id'].nunique()

    # 6. 初始化结果存储
    recall_results = {}

    # 7. 计算每个召回深度的召回率
    for k in recall_levels:
        print(f"计算Recall@{k}...")

        # 7.1 获取每个查询的前k个结果
        topk = run_df[run_df['rank'] <= k]

        # 7.2 连接召回结果和qrels，找出命中
        merged = pd.merge(
            topk[['query_id', 'doc_id']],
            qrels_df[['query_id', 'doc_id', 'relevance']],
            on=['query_id', 'doc_id'],
            how='inner'
        )

        # 7.3 计算每个查询命中的相关文档数
        hits = merged.groupby('query_id')['doc_id'].nunique()

        # 7.4 合并总数和命中数
        recall_df = pd.merge(
            total_relevant.rename('total_relevant'),
            hits.rename('hits'),
            how='left',
            left_index=True,
            right_index=True
        ).fillna(0)

        # 7.5 计算召回率
        recall_df[f'recall@{k}'] = recall_df['hits'] / recall_df['total_relevant']

        # 7.6 处理分母为零的情况
        recall_df.loc[recall_df['total_relevant'] == 0, f'recall@{k}'] = np.nan

        # 7.7 存储结果
        recall_results[k] = recall_df[f'recall@{k}']

    # 8. 创建完整的结果DataFrame
    results_df = pd.DataFrame(recall_results)

    # 9. 计算宏平均召回率
    macro_recall = results_df.mean()

    print("\n宏平均召回率:")
    for k, recall in macro_recall.items():
        print(f"Recall@{k}: {recall:.6f}")

    # 10. 保存结果
    output_path = '/home/hushuang/token pooling/recall_metrics.csv'
    results_df.to_csv(output_path, float_format='%.6f')
    print(f"详细结果已保存至: {output_path}")

    # 11. 计算统计信息
    print("\n详细统计数据:")
    stats_df = results_df.describe().T
    print(stats_df)

    stats_output_path = '/home/hushuang/token pooling/recall_stats_pooling_4.csv'
    stats_df.to_csv(stats_output_path, float_format='%.6f')
    print(f"统计信息已保存至: {stats_output_path}")

    return macro_recall, results_df


if __name__ == "__main__":
    recall_levels = [10, 25, 100, 250, 1000]
    try:
        macro_recall, recall_df = compute_recall_pandas(recall_levels)

        print("\n最终评估结果:")
        for k, recall in macro_recall.items():
            print(f"Recall@{k}: {recall:.6f}")

        print("\n评估完成！")
    except Exception as e:
        print(f"评估过程中发生错误: {e}")
        import traceback

        traceback.print_exc()