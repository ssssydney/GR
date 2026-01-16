#!/usr/bin/env python3
"""
ReLand 端到端测试脚本
====================

测试完整流程:
1. 数据处理
2. 种子用户采样
3. 模拟LLM推理（不调用真实API）
4. 构建Reasoning Pool
5. 检索
6. 生成推荐

使用模拟数据，无需真实数据文件或API Key
"""

import sys
import os
import numpy as np
import json
import tempfile
from typing import Dict, List

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processor import ReLandDataProcessor, load_processed_data
from src.seed_sampler import SeedUserSampler
from src.llm_reasoner import Rationale
from src.reasoning_pool import ReasoningPool, TextEncoder
from src.retriever import Retriever
from src.recommender import ReLandRecommender, ProductMatcher


def generate_mock_data(output_dir: str, n_users: int = 500, n_events: int = 1500):
    """生成模拟数据"""
    print("\n📝 生成模拟数据...")
    
    import pandas as pd
    
    os.makedirs(output_dir, exist_ok=True)
    
    np.random.seed(42)
    
    # 客户数据
    cust_data = {
        'cust_no': [f'U{str(i).zfill(6)}' for i in range(n_users)],
        'birth_ym': [f'{np.random.randint(1960, 2000)}{str(np.random.randint(1,13)).zfill(2)}' 
                    for _ in range(n_users)],
        'loc_cd': np.random.choice(['320200', '320201', '320202', '320203'], n_users),
        'gender': np.random.choice(['M', 'F', 'U'], n_users, p=[0.45, 0.45, 0.1]),
        'init_dt': [f'20{np.random.randint(10,24)}{str(np.random.randint(1,13)).zfill(2)}{str(np.random.randint(1,29)).zfill(2)}' 
                   for _ in range(n_users)],
        'edu_bg': np.random.choice([0, 1, 2, 3, 4, 5, 6, 7], n_users, 
                                   p=[0.05, 0.05, 0.1, 0.2, 0.25, 0.25, 0.08, 0.02]),
        'marriage_situ_cd': np.random.choice([0, 1, 2, 3, 4], n_users, 
                                             p=[0.1, 0.5, 0.3, 0.08, 0.02])
    }
    cust_df = pd.DataFrame(cust_data)
    cust_df.to_csv(f'{output_dir}/cust_dataset.csv', index=False, encoding='utf-8')
    
    # 产品列表
    products = {
        'D': ['D001', 'D002', 'D003', 'D004', 'D005'],
        'C': ['C001', 'C002', 'C003', 'C004'],
        'A': ['A001', 'A002', 'A003'],
        'N': ['N001', 'N002', 'N003'],
        'P': ['P001', 'P002']
    }
    all_products = [p for prods in products.values() for p in prods]
    
    # 事件数据
    active_users = np.random.choice(cust_data['cust_no'], size=int(n_users * 0.7), replace=False)
    
    events = []
    for _ in range(n_events):
        user = np.random.choice(active_users)
        prod = np.random.choice(all_products)
        event_type = np.random.choice(['A', 'B', 'D'], p=[0.5, 0.3, 0.2])
        month = np.random.randint(1, 13)
        day = np.random.randint(1, 29)
        
        events.append({
            'cust_no': user,
            'prod_id': prod,
            'event_id': f'E{str(np.random.randint(1,16)).zfill(4)}',
            'event_type': event_type,
            'event_level': np.random.choice(['1', '2', '3']),
            'event_date': f'2024{str(month).zfill(2)}{str(day).zfill(2)}',
            'event_term': np.random.choice(['', '3M', '6M', '12M', '24M']),
            'event_rate': np.random.choice(['', '1', '2', '3', '4', '5']),
            'event_amt': np.random.choice(['', '1', '2', '3', '4', '5'])
        })
    
    event_df = pd.DataFrame(events)
    event_df.to_csv(f'{output_dir}/event_dataset.csv', index=False, encoding='utf-8')
    
    # 产品属性（多页Excel）
    with pd.ExcelWriter(f'{output_dir}/productLabels_multiSpreadsheets.xlsx') as writer:
        for cat, prods in products.items():
            cat_data = []
            for prod in prods:
                cat_data.append({
                    'prod_id': prod,
                    'prod_name': f'{cat}类产品{prod[-1]}',
                    'term': np.random.choice(['活期', '3个月', '6个月', '1年', '3年']),
                    'rate': np.random.choice(['基准', '上浮5%', '上浮10%', '上浮15%']),
                    'target_group': np.random.choice(['全部客户', '优质客户', '年轻客户', '中老年客户']),
                    'new_flag': 1 if prod in ['C003', 'C004'] else 0
                })
            pd.DataFrame(cat_data).to_excel(writer, sheet_name=cat, index=False)
    
    print(f"  ✓ 客户数据: {n_users} 条")
    print(f"  ✓ 事件数据: {n_events} 条")
    print(f"  ✓ 产品数据: {len(all_products)} 个")
    
    return output_dir


def generate_mock_rationales(seed_users: List[str]) -> Dict[str, Rationale]:
    """生成模拟的LLM Rationale"""
    print("\n🤖 生成模拟Rationale...")
    
    rationales = {}
    categories = ['D', 'C', 'A', 'N', 'P']
    
    preference_templates = [
        "该客户偏好稳健型金融产品，注重本金安全",
        "该客户有较强的消费需求，适合信贷类产品",
        "该客户有一定的投资意识，可推荐理财产品",
        "该客户习惯使用线上渠道，适合推荐数字化服务",
        "该客户支付需求频繁，适合便捷支付产品"
    ]
    
    for i, user_id in enumerate(seed_users):
        idx = i % len(preference_templates)
        
        # 根据用户特征生成不同的推荐
        primary_cat = categories[idx]
        secondary_cats = [c for c in categories if c != primary_cat][:2]
        
        rationale = Rationale(
            user_id=user_id,
            raw_response=f"Step 1: {preference_templates[idx]}\nStep 2: 推荐{primary_cat}类产品\nStep 3: {primary_cat}>{secondary_cats[0]}>{secondary_cats[1]}",
            preference_summary=preference_templates[idx],
            recommended_categories=[primary_cat] + secondary_cats,
            category_reasons=f"基于客户画像，推荐{primary_cat}类产品为首选",
            product_priority=[primary_cat] + secondary_cats,
            success=True
        )
        rationales[user_id] = rationale
    
    print(f"  ✓ 生成 {len(rationales)} 个Rationale")
    return rationales


def test_full_pipeline():
    """测试完整流程"""
    print("\n" + "=" * 70)
    print("ReLand 端到端测试")
    print("=" * 70)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = f"{tmpdir}/raw"
        processed_dir = f"{tmpdir}/processed"
        output_dir = f"{tmpdir}/output"
        
        # ========== Step 1: 数据处理 ==========
        generate_mock_data(raw_dir, n_users=500, n_events=1500)
        
        print("\n" + "-" * 50)
        print("Step 1: 数据处理")
        print("-" * 50)
        
        processor = ReLandDataProcessor(
            cust_file=f"{raw_dir}/cust_dataset.csv",
            event_file=f"{raw_dir}/event_dataset.csv",
            product_file=f"{raw_dir}/productLabels_multiSpreadsheets.xlsx",
            output_dir=processed_dir
        )
        processor.run_pipeline(embed_dim=96)
        
        # 使用load_processed_data加载数据
        data = load_processed_data(processed_dir)
        
        print(f"\n  ✓ 用户画像: {len(data['user_profiles'])} 条")
        print(f"  ✓ 用户行为: {len(data['user_behaviors'])} 条")
        print(f"  ✓ 用户嵌入: {data['user_embeddings'].shape}")
        print(f"  ✓ ID映射: {data['id_mappings']['n_users']} 用户, {data['id_mappings']['n_products']} 产品")
        
        # ========== Step 2: 种子用户采样 ==========
        print("\n" + "-" * 50)
        print("Step 2: 种子用户采样")
        print("-" * 50)
        
        sampler = SeedUserSampler(
            user_embeddings=data['user_embeddings'],
            user_to_idx=data['id_mappings']['user_to_idx'],
            user_behaviors=data['user_behaviors'],
            n_clusters=50,
            random_state=42
        )
        
        seed_users = sampler.adaptive_sampling(
            target_n=50,
            repr_weight=0.5,
            impt_weight=0.3,
            divr_weight=0.2
        )
        
        seed_embeddings = sampler.get_seed_embeddings()
        
        print(f"\n  ✓ 种子用户: {len(seed_users)} 个")
        print(f"  ✓ 种子嵌入: {seed_embeddings.shape}")
        
        # ========== Step 3: 模拟LLM推理 ==========
        print("\n" + "-" * 50)
        print("Step 3: LLM推理（模拟）")
        print("-" * 50)
        
        rationales = generate_mock_rationales(seed_users)
        
        # ========== Step 4: 构建Reasoning Pool ==========
        print("\n" + "-" * 50)
        print("Step 4: 构建Reasoning Pool")
        print("-" * 50)
        
        pool = ReasoningPool(
            text_encoder=TextEncoder(method="hash", embed_dim=128),
            rationale_embed_dim=128
        )
        pool.build_from_results(seed_users, seed_embeddings, rationales)
        
        stats = pool.get_statistics()
        print(f"\n  ✓ Pool条目: {stats['n_entries']} 个")
        print(f"  ✓ 类别分布: {stats['category_distribution']}")
        
        # 保存Pool
        pool_dir = f"{output_dir}/pool"
        pool.save(pool_dir)
        
        # 测试加载
        loaded_pool = ReasoningPool.load(pool_dir)
        print(f"  ✓ Pool加载测试通过: {len(loaded_pool.entries)} 条")
        
        # ========== Step 5: 检索 ==========
        print("\n" + "-" * 50)
        print("Step 5: 检索")
        print("-" * 50)
        
        retriever = Retriever(
            reasoning_pool=pool,
            similarity_method="cosine",
            top_k=3
        )
        
        retrieval_results = retriever.retrieve_all_users(
            user_embeddings=data['user_embeddings'],
            user_to_idx=data['id_mappings']['user_to_idx'],
            show_progress=False
        )
        
        # 检查检索结果
        sample_user = list(retrieval_results.keys())[0]
        sample_result = retrieval_results[sample_user]
        print(f"\n  示例检索结果 (用户 {sample_user}):")
        for seed_id, score, rationale in sample_result[:2]:
            print(f"    - 种子用户: {seed_id}, 相似度: {score:.4f}")
            print(f"      偏好: {rationale['preference_summary'][:30]}...")
        
        # 保存检索结果
        retriever.save_retrieval_results(
            retrieval_results, 
            f"{output_dir}/retrieval_results.json"
        )
        
        # ========== Step 6: 生成推荐 ==========
        print("\n" + "-" * 50)
        print("Step 6: 生成推荐")
        print("-" * 50)
        
        # 构建产品信息
        product_info = {}
        for prod_id, text in data['product_texts'].items():
            category = prod_id[0] if prod_id else ''
            product_info[prod_id] = {
                'category': category,
                'text': text,
                'new_flag': 1 if prod_id in ['C003', 'C004'] else 0
            }
        
        product_matcher = ProductMatcher(product_info)
        
        recommender = ReLandRecommender(
            product_matcher=product_matcher,
            user_behaviors=data['user_behaviors'],
            top_n=5,
            category_diversity=True
        )
        
        recommendations = recommender.batch_recommend(
            retrieval_results=retrieval_results,
            show_progress=False
        )
        
        # 检查推荐结果
        sample_rec = recommendations[sample_user]
        print(f"\n  示例推荐结果 (用户 {sample_user}):")
        print(f"    推荐产品: {sample_rec.recommended_products}")
        print(f"    推荐类别: {sample_rec.recommended_categories}")
        print(f"    置信度: {sample_rec.confidence:.4f}")
        print(f"    偏好总结: {sample_rec.preference_summary[:40]}...")
        
        # 保存推荐结果
        recommender.save_recommendations(
            recommendations,
            f"{output_dir}/recommendations.json"
        )
        
        # ========== 测试统计 ==========
        print("\n" + "=" * 70)
        print("测试统计")
        print("=" * 70)
        
        total_users = len(data['user_profiles'])
        users_with_rec = len(recommendations)
        avg_products = np.mean([len(r.recommended_products) for r in recommendations.values()])
        avg_confidence = np.mean([r.confidence for r in recommendations.values()])
        
        print(f"  总用户数: {total_users}")
        print(f"  获得推荐: {users_with_rec} ({users_with_rec/total_users*100:.1f}%)")
        print(f"  平均推荐产品数: {avg_products:.2f}")
        print(f"  平均置信度: {avg_confidence:.4f}")
        
        # 类别覆盖
        all_rec_cats = set()
        for rec in recommendations.values():
            all_rec_cats.update(rec.recommended_categories)
        print(f"  类别覆盖: {sorted(all_rec_cats)}")
        
        print("\n" + "=" * 70)
        print("✅ 端到端测试通过！")
        print("=" * 70)


if __name__ == "__main__":
    test_full_pipeline()
