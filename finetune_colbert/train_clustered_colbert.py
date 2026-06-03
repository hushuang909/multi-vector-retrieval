import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import torch
import random
import torch.nn as nn
import numpy as np
import json, time

from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import datetime

from transformers import AdamW, get_linear_schedule_with_warmup
from colbert.infra import ColBERTConfig
from colbert.infra import Run, RunConfig
from colbert.training.rerank_batcher import RerankBatcher

from colbert.utils.amp import MixedPrecisionManager
from colbert.training.lazy_batcher import LazyBatcher
from colbert.parameters import DEVICE

from colbert.modeling.reranker.electra import ElectraReranker
from colbert.utils.utils import print_message
from colbert.training.utils import print_progress, manage_checkpoints

# 使用你之前实现的硬聚类版本模型（继承 ColBERT）
# 请确保路径与文件名符合你的工程结构
from colbert_with_clustering import ClusteredColBERT


def train_clustered(config: ColBERTConfig, triples, queries=None, collection=None, model_save_path=None):
    """
    改进版训练入口：
    - 当 config.cluster_enabled == True 时，使用 ClusteredColBERT，在 doc() 阶段对每个文档内部进行硬 KMeans 聚类降维。
    - 其他训练流程与原版保持一致（优化器、AMP、DDP、scheduler 等）。
    - 保持与原 LazyBatcher / RerankBatcher 的接口兼容。
    """
    config.checkpoint = config.checkpoint or 'bert-base-uncased'

    if config.rank < 1:
        config.help()

    # 设定随机种子
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)

    # DDP 的 batch 校验与拆分
    assert config.bsize % config.nranks == 0, (config.bsize, config.nranks)
    config.bsize = config.bsize // config.nranks

    print("Using config.bsize =", config.bsize, "(per process) and config.accumsteps =", config.accumsteps)

    # 选择 reader
    if collection is not None:
        if config.reranker:
            reader = RerankBatcher(config, triples, queries, collection, (0 if config.rank == -1 else config.rank), config.nranks)
        else:
            reader = LazyBatcher(config, triples, queries, collection, (0 if config.rank == -1 else config.rank), config.nranks)
    else:
        raise NotImplementedError("collection 不能为空；当前训练管线仅支持从 collection 读取。")

    # 选择模型：当 cluster_enabled 为 True 时，启用 ClusteredColBERT
    if not config.reranker:
        if getattr(config, 'cluster_enabled', False):
            print_message("#> Using ClusteredColBERT with document token clustering enabled.")
            colbert = ClusteredColBERT(name=config.checkpoint, cluster_colbert_config=config)
        else:
            from colbert.modeling.colbert import ColBERT  # 原始模型
            colbert = ColBERT(name=config.checkpoint, colbert_config=config)
    else:
        colbert = ElectraReranker.from_pretrained(config.checkpoint)

    colbert = colbert.to(DEVICE)
    colbert.train()

    # DDP 包装
    if config.nranks > 1:
        colbert = torch.nn.parallel.DistributedDataParallel(
            colbert, device_ids=[config.rank],
            output_device=config.rank,
            find_unused_parameters=True
        )

    if config.nranks > 1:
        optimizer = AdamW(filter(lambda p: p.requires_grad, colbert.module.parameters()),
                          lr=config.lr, eps=1e-8)
    else:
        optimizer = AdamW(filter(lambda p: p.requires_grad, colbert.parameters()),
                          lr=config.lr, eps=1e-8)
    optimizer.zero_grad()


    # 学习率调度
    scheduler = None
    if config.warmup is not None:
        print(f"#> LR will use {config.warmup} warmup steps and linear decay over {config.maxsteps} steps.")
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=config.warmup, num_training_steps=config.maxsteps
        )

    # 逐步解冻 BERT（如果设定了 warmup_bert）
    warmup_bert = config.warmup_bert
    if warmup_bert is not None:
        set_bert_grad(colbert, False)

    # AMP
    amp = MixedPrecisionManager(config.amp)
    labels = torch.zeros(config.bsize, dtype=torch.long, device=DEVICE)

    train_loss = None
    train_loss_mu = 0.999
    start_batch_idx = 0

    # # 日志设置：每隔 log_every 步记录一次训练指标到 JSONL 文件
    # log_every = 100  # 你想每隔多少步记录一次
    # log_path = os.path.join(model_save_path, "train_metrics.jsonl")
    # is_master = (getattr(config, "rank", 0) < 1)
    # log_f = open(log_path, "a", buffering=1, encoding="utf-8") if is_master else None

    writer = None
    tb_base = Path(model_save_path) / "tensorboard"

    if getattr(config, "rank", 0) < 1:
        run_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = tb_base / f"run_{run_tag}"
        log_dir.mkdir(parents=True, exist_ok=True)

        writer = SummaryWriter(log_dir=str(log_dir))
        print(f"#> TensorBoard logging to: {log_dir}")

    # 主训练循环
    try:
        for batch_idx, BatchSteps in zip(range(start_batch_idx, config.maxsteps), reader):
            # warmup_bert 达到步数后解冻
            if (warmup_bert is not None) and warmup_bert <= batch_idx:
                set_bert_grad(colbert, True)
                warmup_bert = None

            this_batch_loss = 0.0

            for batch in BatchSteps:
                with amp.context():
                    # 兼容 LazyBatcher / RerankBatcher 两种 batch 格式
                    try:
                        queries, passages, target_scores = batch
                        encoding = [queries, passages]
                    except Exception:
                        encoding, target_scores = batch
                        encoding = [encoding.to(DEVICE)]

                    scores_raw, scores_cluster = colbert.forward_dual(*encoding)

                    # if config.use_ib_negatives:
                    #     scores, ib_loss = scores

                    scores_raw = scores_raw.view(-1, config.nway)
                    scores_cluster = scores_cluster.view(-1, config.nway)


                    # 使用蒸馏或标准交叉熵
                    # if len(target_scores) and not config.ignore_scores:
                    #     target_scores = torch.tensor(target_scores).view(-1, config.nway).to(DEVICE)
                    #     target_scores = target_scores * config.distillation_alpha
                    #     target_scores = torch.nn.functional.log_softmax(target_scores, dim=-1)
                    #
                    #     log_scores = torch.nn.functional.log_softmax(scores, dim=-1)
                    #     loss = torch.nn.KLDivLoss(reduction='batchmean', log_target=True)(log_scores, target_scores)
                    # else:
                    loss_raw = nn.CrossEntropyLoss()(scores_raw, labels[:scores_raw.size(0)])
                    loss_cluster = nn.CrossEntropyLoss()(scores_cluster, labels[:scores_cluster.size(0)])

                    lam_max = getattr(config, "lambda_cluster", 0.1)
                    # warm = getattr(config, "warmup_cluster_steps", 20000)
                    # lam = lam_max * min(1.0, batch_idx / float(warm))
                    lam = lam_max
                    loss = (1 - lam) * loss_raw + lam * loss_cluster

                    # IB negatives 额外损失
                    # if config.use_ib_negatives:
                    #     if config.rank < 1:
                    #         print('\t\t\t\t', loss.item(), ib_loss.item())
                    #     loss += ib_loss

                    # 梯度累积
                    loss = loss / config.accumsteps

                if config.rank < 1:
                    print_progress(scores_raw)
                    print_progress(scores_cluster)

                amp.backward(loss)
                this_batch_loss += loss.item()


            # 平滑损失
            train_loss = this_batch_loss if train_loss is None else train_loss
            train_loss = train_loss_mu * train_loss + (1 - train_loss_mu) * this_batch_loss

            # 优化器步进
            amp.step(colbert, optimizer, scheduler)

            if writer is not None:
                step = batch_idx + 1
                lr = optimizer.param_groups[0]["lr"]
                writer.add_scalar("train/loss_step", this_batch_loss, step)
                writer.add_scalar("train/loss_ema", train_loss, step)
                writer.add_scalar("train/lr", lr, step)

            # 日志与 checkpoint
            if config.rank < 1:
                print_message(batch_idx, train_loss)
                manage_checkpoints(config, colbert, optimizer, batch_idx + 1, savepath=model_save_path)
    except KeyboardInterrupt:
        if config.rank < 1:
            print_message("#> Training interrupted by user (KeyboardInterrupt). Flushing logs...")
    # 不要 raise，这样会走到 finally 清理
    finally:
        if writer is not None:
            writer.flush()
            writer.close()


            # if log_f is not None and ((batch_idx + 1) % log_every == 0 or batch_idx == 0):
            #     rec = {
            #         "step": int(batch_idx + 1),
            #         "loss": float(train_loss),  # 平滑后的 loss
            #         # "score": float(scores.mean().item()),  # 先用一个简单可用的 score（你可替换）
            #         "time": time.time(),
            #     }
            #     log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            #     log_f.flush()
            #     os.fsync(log_f.fileno())
    # finally:
    #     if log_f is not None:
    #         log_f.close()

    # 训练结束
    if config.rank < 1:
        print_message("#> Done with all triples!")
        ckpt_path = manage_checkpoints(
            config, colbert, optimizer, batch_idx + 1, savepath=model_save_path, consumed_all_triples=True
        )
        return ckpt_path  # TODO: 可扩展为返回最佳 checkpoint，而不是最后一个


def set_bert_grad(colbert, value: bool):
    """
    与原版保持一致：控制 BERT 参数的 requires_grad。
    兼容 DDP 包装（colbert.module）。
    """
    try:
        for p in colbert.bert.parameters():
            assert p.requires_grad is (not value)
            p.requires_grad = value
    except AttributeError:
        # 如果已包裹在 DDP 中
        set_bert_grad(colbert.module, value)


if __name__ == "__main__":

    # 单机单卡
    with Run().context(RunConfig(nranks=1, experiment="clustered_colbert")):
        config = ColBERTConfig(
            bsize=128,
            # lr=3e-6,
            lr=6e-6,
            maxsteps=20000,
            warmup=20000,
            # warmup=10000,
            doc_maxlen=220,
            dim=128,
            similarity='cosine',
            nway=2,
            # nranks=2,
            use_ib_negatives=False,
            amp=True,  # 建议开启混合精度
            checkpoint='/home/hushuang/.cache/huggingface/hub/models--colbert-ir--colbertv2.0/snapshots/c1e84128e85ef755c096a95bdb06b47793b13acf/'
        )

        # 动态添加聚类相关参数（如果未内置）
        config.cluster_enabled = True
        config.cluster_factor = 4  # 每 ~4 个 token 聚成 1 个
        config.cluster_seed = 12345
        config.cluster_min_tokens = 4  # 少于 8 个 token 不聚类
        config.cluster_linkage = "ward"
        config.cluster_metric = "euclidean"


        # 数据路径
        triples = '/home/hushuang/ir/qidpidtriples.train.full.2.json'
        queries = '/home/hushuang/ir/queries.train.tsv'
        collection = '/home/hushuang/ir/collection.tsv'

        # 保存目录
        save_path = '/home/hushuang/ir/finetune_model/hierarchical_clustering_0513/'
        # os.makedirs(save_dir, exist_ok=True)

        import colbert.training.utils as train_utils

        train_utils.SAVED_CHECKPOINTS = set(range(1000, config.maxsteps + 1, 1000))
        train_utils.SAVED_CHECKPOINTS.add(config.maxsteps)

        ckpt_path = train_clustered(
            config,
            triples,
            queries=queries,
            collection=collection,
            model_save_path=save_path
        )
        print("Checkpoint saved to:", ckpt_path)