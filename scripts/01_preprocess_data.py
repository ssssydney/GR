#!/usr/bin/env python3
"""
ReLand 数据预处理脚本
====================

用法:
    python scripts/01_preprocess_data.py

或指定数据路径:
    python scripts/01_preprocess_data.py \
        --cust_file ./data/raw/cust_dataset.csv \
        --event_file ./data/raw/event_dataset.csv \
        --product_file ./data/raw/productLabels_multiSpreadsheets.xlsx
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processor import ReLandDataProcessor


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='ReLand 数据预处理')
    
    # 默认路径
    default_data_dir = './data/raw/'
    
    parser.add_argument(
        '--cust_file', 
        type=str, 
        default=f'{default_data_dir}/cust_dataset.csv',
        help='客户数据文件路径'
    )
    parser.add_argument(
        '--event_file', 
        type=str, 
        default=f'{default_data_dir}/event_dataset.csv',
        help='事件数据文件路径'
    )
    parser.add_argument(
        '--product_file', 
        type=str, 
        default=f'{default_data_dir}/productLabels_multiSpreadsheets.xlsx',
        help='产品数据文件路径'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default='./data/processed/',
        help='输出目录'
    )
    parser.add_argument(
        '--embed_dim', 
        type=int, 
        default=96,
        help='用户嵌入维度'
    )
    parser.add_argument(
        '--random_state', 
        type=int, 
        default=42,
        help='随机种子'
    )
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    for name, path in [
        ('客户数据', args.cust_file),
        ('事件数据', args.event_file),
        ('产品数据', args.product_file)
    ]:
        if not os.path.exists(path):
            print(f"❌ 错误: {name}文件不存在: {path}")
            print(f"\n请确保数据文件已放置在正确位置，或使用命令行参数指定路径")
            return
            
    # 运行数据处理
    processor = ReLandDataProcessor(
        cust_file=args.cust_file,
        event_file=args.event_file,
        product_file=args.product_file,
        output_dir=args.output_dir,
        random_state=args.random_state
    )
    
    result = processor.run_pipeline(embed_dim=args.embed_dim)
    
    print("\n" + "=" * 60)
    print("处理完成！生成的文件:")
    print("=" * 60)
    print(f"  📁 {args.output_dir}/")
    print(f"     ├── user_profiles.json      (用户画像文本)")
    print(f"     ├── user_behaviors.json     (用户行为序列)")
    print(f"     ├── user_behavior_texts.json(用户行为描述)")
    print(f"     ├── product_texts.json      (产品描述文本)")
    print(f"     ├── user_embeddings.npy     (用户嵌入向量)")
    print(f"     ├── id_mappings.json        (ID映射关系)")
    print(f"     └── data_report.txt         (数据统计报告)")


if __name__ == "__main__":
    main()
