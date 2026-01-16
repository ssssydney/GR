#!/usr/bin/env python3
"""
ReLand 全样本运行脚本 (多线程版)
====================

更新点:
1. 支持多Key并发 (逗号分隔 --api-key)
2. 支持设置线程数 (--max-workers)
"""

import sys
import os
import argparse
import json
import time
from datetime import datetime

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.data_processor import load_processed_data
from src.seed_sampler import SeedUserSampler
from src.llm_reasoner import LLMConfig, LLMReasoner
from src.reasoning_pool import ReasoningPool, TextEncoder
from src.retriever import Retriever
from src.recommender import ReLandRecommender, ProductMatcher


def parse_args():
    parser = argparse.ArgumentParser(description='ReLand 全样本运行')
    
    # 数据路径
    parser.add_argument('--data-dir', type=str, default='./data/processed/',
                       help='预处理数据目录')
    parser.add_argument('--output-dir', type=str, default='./output/',
                       help='输出目录')
    
    # 采样参数
    parser.add_argument('--n-seeds', type=int, default=2000,
                       help='种子用户数量 (默认: 2000)')
    parser.add_argument('--n-clusters', type=int, default=400,
                       help='K-Means聚类数 (默认: 400)')
    
    # LLM参数
    parser.add_argument('--api-key', type=str, default=None,
                       help='OpenRouter API Key (多个Key用逗号分隔)')
    parser.add_argument('--model', type=str, default='qwen/qwen3-14b',
                       help='LLM模型')
    
    # === 修复点：加回 batch-size ===
    parser.add_argument('--batch-size', type=int, default=10,
                       help='批处理大小/保存频率 (默认: 10)')
    # ============================
    
    parser.add_argument('--max-workers', type=int, default=10,
                       help='LLM请求并发线程数 (默认: 10)')
    
    # 检索参数
    parser.add_argument('--top-k', type=int, default=1,
                       help='检索返回数量')
    
    # 推荐参数
    parser.add_argument('--top-n', type=int, default=5,
                       help='推荐产品数量')
    
    # 控制参数
    parser.add_argument('--skip-llm', action='store_true',
                       help='跳过LLM推理，使用已有的rationales')
    parser.add_argument('--only-active', action='store_true',
                       help='只为有行为的用户生成推荐')
    
    return parser.parse_args()



def main():
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("ReLand 全样本运行 (多线程加速版)")
    print("=" * 70)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"配置:")
    print(f"  种子用户数: {args.n_seeds}")
    print(f"  线程数: {args.max_workers}")
    print(f"  LLM模型: {args.model}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ========== Step 1: 加载数据 ==========
    print("\n" + "-" * 50)
    print("Step 1: 加载预处理数据")
    print("-" * 50)
    
    data = load_processed_data(args.data_dir)
    
    user_profiles = data['user_profiles']
    user_behaviors = data['user_behaviors']
    user_behavior_texts = data['user_behavior_texts']
    product_texts = data['product_texts']
    user_embeddings = data['user_embeddings']
    id_mappings = data['id_mappings']
    
    user_to_idx = id_mappings['user_to_idx']
    n_users = id_mappings['n_users']
    n_products = id_mappings['n_products']
    
    print(f"\n  总用户数: {n_users:,}")
    print(f"  有行为用户: {len(user_behaviors):,}")
    
    # ========== Step 2: 种子用户采样 ==========
    print("\n" + "-" * 50)
    print("Step 2: 种子用户采样")
    print("-" * 50)
    
    seed_path = f"{args.output_dir}/seed_users.json"
    
    if os.path.exists(seed_path) and not args.skip_llm:
        print(f"  发现已有采样结果: {seed_path}")
        print("  是否使用已有结果? (输入 'n' 重新采样，其他继续)")
        # 这里的交互逻辑可以根据需要调整，默认直接加载
        with open(seed_path, 'r') as f:
            seed_data = json.load(f)
        seed_users = seed_data['seed_users']
        # 确保索引在范围内
        valid_seed_users = [u for u in seed_users if u in user_to_idx]
        seed_indices = [user_to_idx[u] for u in valid_seed_users]
        seed_embeddings = user_embeddings[seed_indices]
        seed_users = valid_seed_users # 更新为有效的种子用户
        print(f"  ✓ 加载 {len(seed_users)} 个种子用户")
    else:
        sampler = SeedUserSampler(
            user_embeddings=user_embeddings,
            user_to_idx=user_to_idx,
            user_behaviors=user_behaviors,
            n_clusters=args.n_clusters,
            random_state=42
        )
        
        seed_users = sampler.adaptive_sampling(
            target_n=args.n_seeds,
            repr_weight=0.5,
            impt_weight=0.3,
            divr_weight=0.2
        )
        
        seed_embeddings = sampler.get_seed_embeddings()
        sampler.save_sampling_result(args.output_dir)
    
    # ========== Step 3: LLM推理 (多线程) ==========
    print("\n" + "-" * 50)
    print("Step 3: LLM推理生成Rationale (多线程)")
    print("-" * 50)
    
    rationale_path = f"{args.output_dir}/rationales.json"
    
    if args.skip_llm:
        if os.path.exists(rationale_path):
            print(f"  跳过LLM推理，加载已有结果: {rationale_path}")
            from src.llm_reasoner import load_rationales
            rationales = load_rationales(rationale_path)
            print(f"  ✓ 加载 {len(rationales)} 个Rationale")
        else:
            raise FileNotFoundError(f"未找到 {rationale_path}")
    else:
        # 获取API Key (支持逗号分隔多个Key)
        env_key = os.environ.get('OPENROUTER_API_KEY', '')
        raw_api_key = args.api_key or env_key
        
        if not raw_api_key:
            raise ValueError("请提供API Key")
        
        # 处理多个Key
        api_keys = [k.strip() for k in raw_api_key.split(',') if k.strip()]
        
        # 初始化LLM
        config = LLMConfig(
            api_key=api_keys,  # 传入列表
            base_url="https://openrouter.ai/api/v1",
            model=args.model,
            max_tokens=500,
            temperature=0.7,
            timeout=120,
            max_retries=3,
            retry_delay=2.0
        )
        
        reasoner = LLMReasoner(config)
        
        # 批量推理 (使用多线程)
        start_time = time.time()
        
        rationales = reasoner.batch_generate(
            seed_users=seed_users,
            user_profiles=user_profiles,
            user_behavior_texts=user_behavior_texts,
            batch_size=args.batch_size,
            max_workers=args.max_workers,  # 传入线程数
            save_interval=50,
            output_path=rationale_path,
            show_progress=True
        )
        
        elapsed = time.time() - start_time
        print(f"\n  LLM推理耗时: {elapsed/60:.1f} 分钟")
        if len(seed_users) > 0:
            print(f"  平均每用户: {elapsed/len(seed_users):.2f} 秒")
    
    # ========== Step 4: 构建Reasoning Pool ==========
    print("\n" + "-" * 50)
    print("Step 4: 构建Reasoning Pool")
    print("-" * 50)
    
    pool = ReasoningPool(
        text_encoder=TextEncoder(method="hash", embed_dim=256),
        rationale_embed_dim=256
    )
    
    pool.build_from_results(seed_users, seed_embeddings, rationales)
    
    pool_dir = f"{args.output_dir}/reasoning_pool"
    pool.save(pool_dir)
    
    # ========== Step 5: 全量检索 ==========
    print("\n" + "-" * 50)
    print("Step 5: 全量用户检索")
    print("-" * 50)
    
    retriever = Retriever(
        reasoning_pool=pool,
        similarity_method="cosine",
        top_k=args.top_k
    )
    
    target_users = list(user_behaviors.keys()) if args.only_active else list(user_to_idx.keys())
    
    retrieval_results = retriever.retrieve_batch(
        user_ids=target_users,
        user_embeddings=user_embeddings,
        user_to_idx=user_to_idx,
        show_progress=True
    )
    
    retriever.save_retrieval_results(retrieval_results, f"{args.output_dir}/retrieval_results.json")
    
    # ========== Step 6: 生成推荐 ==========
    print("\n" + "-" * 50)
    print("Step 6: 生成推荐")
    print("-" * 50)
    
    product_info = {}
    for prod_id, text in product_texts.items():
        category = prod_id[0] if prod_id and prod_id[0] in 'DCANP' else ''
        is_new = 'new_flag' in text.lower() or (category == 'C' and '新' in text)
        product_info[prod_id] = {
            'category': category,
            'text': text,
            'new_flag': 1 if is_new else 0
        }
    
    product_matcher = ProductMatcher(product_info)
    recommender = ReLandRecommender(
        product_matcher=product_matcher,
        user_behaviors=user_behaviors,
        top_n=args.top_n
    )
    
    recommendations = recommender.batch_recommend(retrieval_results, show_progress=True)
    
    recommender.save_recommendations(recommendations, f"{args.output_dir}/recommendations.json")
    
    print("\n" + "=" * 70)
    print("运行完成")
    print("=" * 70)


if __name__ == "__main__":
    main()