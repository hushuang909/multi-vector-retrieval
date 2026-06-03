import pandas as pd
from ranx import Qrels, Run, evaluate
import json


# 加载标注数据（tsv）并转换为 qrels 格式
qrels_df = pd.read_csv(
    "/home/hushuang/ir/msmarco/qrels/dev.tsv",
    sep="\t",
    names=["query-id", "corpus-id", "score"],
    dtype={"query-id": str, "corpus-id": str, "score": int},
    header=0,
    skiprows=1
    )
qrels_df["query-id"] = qrels_df["query-id"].astype(str).str.strip()
qrels_df["corpus-id"] = qrels_df["corpus-id"].astype(str).str.strip()

qrels = Qrels.from_df(
    qrels_df,
    q_id_col="query-id",
    doc_id_col="corpus-id",
    score_col="score"
)

# 加载检索结果（parquet）并转换为 run 格式
# run_df = pd.read_parquet("/home/hushuang/ir/msmarco/random fourier features/top1000_results_rerank_gamma10_D2000_true_length.parquet")

run_df = pd.read_parquet("/data1/hushuang/random_fourier_features/results_rff_rank_gamma=3.5_D=10000.parquet")

run_df["qid"] = run_df["qid"].astype(str).str.strip()  # 强制转换并清理
run_df["pid"] = run_df["pid"].astype(str).str.strip()
run_df["score"] = run_df["score"].astype(float)

run = Run.from_df(
    run_df,
    q_id_col="qid",
    doc_id_col="pid",
    score_col="score",
)

# 计算 Recall@k 指标
metrics = evaluate(
    qrels=qrels,
    run=run,
    metrics=["recall@10", "recall@25", "recall@100", "recall@250", "recall@1000", "recall@2500", "recall@5000", "recall@10000"],
    make_comparable=True  # 自动对齐 qrels 和 run 中的 query
)

pretty_metrics = {
    k: round(float(v), 3) for k, v in metrics.items()
}
print(json.dumps(pretty_metrics, indent=2))

with open("/data1/hushuang/random_fourier_features/results_rff_rank_gamma=3.5_D=10000.txt", "w") as f:
    for metric, value in metrics.items():
        f.write(f"{metric.ljust(12)}: {value:.3f}\n")