#!/usr/bin/env python3
"""
ReLand 数据处理模块测试脚本
=========================

功能:
1. 生成模拟数据
2. 测试数据处理流程
3. 验证输出格式

用法:
    python scripts/test_data_processor.py
"""

import sys
import os
import tempfile
import pandas as pd
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processor import ReLandDataProcessor


def generate_mock_data(n_users=1000, n_events=3000, output_dir=None):
    """
    生成模拟数据用于测试
    
    Args:
        n_users: 用户数量
        n_events: 事件数量
        output_dir: 输出目录
        
    Returns:
        (cust_file, event_file, product_file) 文件路径
    """
    print("=" * 60)
    print(f"生成模拟数据: {n_users} 用户, {n_events} 事件")
    print("=" * 60)
    
    if output_dir is None:
        output_dir = tempfile.mkdtemp()
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 生成客户数据
    print("\n生成客户数据...")
    np.random.seed(42)
    
    cust_data = {
        'cust_no': [f'U{i:06d}' for i in range(n_users)],
        'birth_ym': [f'{np.random.randint(1955, 2002)}-{np.random.randint(1, 13):02d}' 
                     for _ in range(n_users)],
        'loc_cd': np.random.choice(['001', '002', '003', '004', '005'], n_users),
        'gender': np.random.choice(['M', 'F', 'U'], n_users, p=[0.45, 0.45, 0.1]),
        'init_dt': pd.date_range('2015-01-01', '2024-06-01', periods=n_users).strftime('%Y-%m-%d'),
        'edu_bg': np.random.choice([0, 1, 2, 3, 4, 5, 6], n_users, p=[0.1, 0.05, 0.15, 0.2, 0.25, 0.2, 0.05]),
        'marriage_situ_cd': np.random.choice([0, 1, 2, 3], n_users, p=[0.1, 0.5, 0.35, 0.05])
    }
    
    cust_df = pd.DataFrame(cust_data)
    cust_file = f'{output_dir}/cust_dataset.csv'
    cust_df.to_csv(cust_file, index=False)
    print(f"  ✓ 客户数据: {cust_file}")
    
    # 2. 生成事件数据
    print("\n生成事件数据...")
    
    # 产品ID列表
    products = {
        'D': [f'D{i:03d}' for i in range(1, 11)],   # 储蓄类 10个
        'C': [f'C{i:03d}' for i in range(1, 6)],    # 信贷类 5个
        'A': [f'A{i:03d}' for i in range(1, 8)],    # 理财类 7个
        'N': [f'N{i:03d}' for i in range(1, 5)],    # 渠道类 4个
        'P': [f'P{i:03d}' for i in range(1, 4)]     # 支付类 3个
    }
    all_products = sum(products.values(), [])
    
    event_ids = ['E0001', 'E0004', 'E0007', 'E0009', 'E0010', 'E0011', 'E0015']
    
    events = []
    for _ in range(n_events):
        user = np.random.choice(cust_data['cust_no'])
        prod = np.random.choice(all_products)
        event_type = np.random.choice(['A', 'B', 'D'], p=[0.6, 0.2, 0.2])
        event_date = pd.Timestamp('2024-01-01') + pd.Timedelta(days=np.random.randint(0, 365))
        
        events.append({
            'cust_no': user,
            'prod_id': prod,
            'event_id': np.random.choice(event_ids),
            'event_type': event_type,
            'event_level': np.random.choice(['1', '2', '3']),
            'event_date': event_date.strftime('%Y-%m-%d'),
            'event_term': np.random.choice(['3M', '6M', '12M', '24M', None]),
            'event_rate': np.random.choice(['低', '中', '高', None]),
            'event_amt': np.random.choice(['1', '2', '3', '4', '5', None])
        })
    
    event_df = pd.DataFrame(events)
    event_file = f'{output_dir}/event_dataset.csv'
    event_df.to_csv(event_file, index=False)
    print(f"  ✓ 事件数据: {event_file}")
    
    # 3. 生成产品数据 (多sheet Excel)
    print("\n生成产品数据...")
    product_file = f'{output_dir}/productLabels_multiSpreadsheets.xlsx'
    
    with pd.ExcelWriter(product_file) as writer:
        for cat, prods in products.items():
            cat_data = {
                'prod_id': prods,
                'prod_name': [f'{cat}类产品_{i}' for i in range(1, len(prods)+1)],
                'term': np.random.choice(['3M', '6M', '12M', '24M'], len(prods)),
                'rate': np.random.choice(['低', '中', '高'], len(prods)),
                'target_group': np.random.choice(['青年', '中年', '老年', '全客群'], len(prods)),
                'new_flag': np.random.choice([0, 1], len(prods), p=[0.8, 0.2])
            }
            cat_df = pd.DataFrame(cat_data)
            cat_df.to_excel(writer, sheet_name=f'{cat}类产品', index=False)
            
    print(f"  ✓ 产品数据: {product_file}")
    
    return cust_file, event_file, product_file


def test_data_processor():
    """测试数据处理器"""
    print("\n" + "🧪" * 30)
    print("测试 ReLandDataProcessor")
    print("🧪" * 30)
    
    # 创建临时目录
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = f'{tmpdir}/raw'
        processed_dir = f'{tmpdir}/processed'
        os.makedirs(raw_dir, exist_ok=True)
        
        # 生成模拟数据
        cust_file, event_file, product_file = generate_mock_data(
            n_users=500, 
            n_events=1500,
            output_dir=raw_dir
        )
        
        # 初始化处理器
        print("\n" + "=" * 60)
        print("初始化数据处理器...")
        print("=" * 60)
        
        processor = ReLandDataProcessor(
            cust_file=cust_file,
            event_file=event_file,
            product_file=product_file,
            output_dir=processed_dir,
            random_state=42
        )
        
        # 运行完整流程
        result = processor.run_pipeline(embed_dim=96)
        
        # 验证输出
        print("\n" + "=" * 60)
        print("验证输出...")
        print("=" * 60)
        
        # 检查用户画像
        assert len(result['user_profiles']) == 500, "用户画像数量不匹配"
        sample_profile = list(result['user_profiles'].values())[0]
        assert '岁' in sample_profile, "用户画像格式错误"
        print(f"  ✓ 用户画像: {len(result['user_profiles'])} 条")
        
        # 检查用户行为
        assert len(result['user_behaviors']) > 0, "用户行为为空"
        print(f"  ✓ 用户行为: {len(result['user_behaviors'])} 条")
        
        # 检查产品描述
        assert len(result['product_texts']) > 0, "产品描述为空"
        print(f"  ✓ 产品描述: {len(result['product_texts'])} 条")
        
        # 检查用户嵌入
        assert result['user_embeddings'].shape == (500, 96), "用户嵌入形状错误"
        print(f"  ✓ 用户嵌入: {result['user_embeddings'].shape}")
        
        # 检查ID映射
        assert len(result['user_to_idx']) == 500, "用户ID映射数量不匹配"
        print(f"  ✓ 用户ID映射: {len(result['user_to_idx'])} 条")
        
        # 检查文件是否保存
        expected_files = [
            'user_profiles.json',
            'user_behaviors.json',
            'user_behavior_texts.json',
            'product_texts.json',
            'user_embeddings.npy',
            'id_mappings.json',
            'data_report.txt'
        ]
        
        print("\n  检查保存的文件:")
        for filename in expected_files:
            filepath = f'{processed_dir}/{filename}'
            if os.path.exists(filepath):
                size = os.path.getsize(filepath)
                print(f"    ✓ {filename} ({size:,} bytes)")
            else:
                print(f"    ✗ {filename} (不存在)")
                
        print("\n" + "=" * 60)
        print("✅ 所有测试通过!")
        print("=" * 60)
        
        return True


def demo_usage():
    """演示如何使用数据处理模块"""
    print("\n" + "📖" * 30)
    print("使用示例")
    print("📖" * 30)
    
    print("""
# 基本用法
# ========

from src.data_processor import ReLandDataProcessor

# 初始化处理器
processor = ReLandDataProcessor(
    cust_file='./data/raw/cust_dataset.csv',
    event_file='./data/raw/event_dataset.csv',
    product_file='./data/raw/productLabels_multiSpreadsheets.xlsx',
    output_dir='./data/processed/',
    random_state=42
)

# 运行完整流程
result = processor.run_pipeline(embed_dim=96)

# 访问处理结果
user_profiles = result['user_profiles']      # Dict[cust_no, profile_text]
user_behaviors = result['user_behaviors']    # Dict[cust_no, List[behavior]]
user_embeddings = result['user_embeddings']  # np.ndarray (n_users, embed_dim)

# 或者分步执行
# ============

processor.load_raw_data()           # 加载原始数据
processor.process_user_profiles()   # 生成用户画像
processor.process_behaviors()       # 构建行为序列
processor.process_products()        # 处理产品属性
processor.build_user_embeddings()   # 生成用户嵌入
processor.save_processed_data()     # 保存结果

# 加载已处理的数据
# ================

from src.data_processor import load_processed_data

data = load_processed_data('./data/processed/')
user_profiles = data['user_profiles']
user_embeddings = data['user_embeddings']
""")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='测试数据处理模块')
    parser.add_argument('--demo', action='store_true', help='显示使用示例')
    
    args = parser.parse_args()
    
    if args.demo:
        demo_usage()
    else:
        test_data_processor()
