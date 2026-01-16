#!/usr/bin/env python3
"""
ReLand 数据处理模块
==================

功能:
1. 加载原始数据 (客户、事件、产品)
2. 用户画像文本化
3. 行为序列构建与文本化
4. 产品属性文本化
5. 用户嵌入生成

输出:
- user_profiles.json: 用户画像文本
- user_behaviors.json: 用户行为序列
- product_texts.json: 产品描述文本
- user_embeddings.npy: 用户嵌入向量
- id_mappings.json: ID映射关系
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import json
import os
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

warnings.filterwarnings('ignore')


# ==================== 配置常量 ====================

# 学历编码映射
EDU_MAPPING = {
    0: '未知',
    1: '小学及以下',
    2: '初中',
    3: '高中/中专',
    4: '大专',
    5: '本科',
    6: '硕士',
    7: '博士'
}

# 婚姻状况编码映射
MARRIAGE_MAPPING = {
    0: '未知',
    1: '已婚',
    2: '未婚',
    3: '离异',
    4: '丧偶'
}

# 性别编码映射
GENDER_MAPPING = {
    'M': '男性',
    'F': '女性',
    'U': '未知'
}

# 事件类型映射
EVENT_TYPE_MAPPING = {
    'A': '开立',
    'B': '开通',
    'D': '关闭'
}

# 事件ID映射
EVENT_ID_MAPPING = {
    'E0001': '信用卡开立',
    'E0002': '信用卡激活',
    'E0003': '信用卡关闭',
    'E0004': '借款发生',
    'E0005': '借款到期',
    'E0006': '借款结清',
    'E0007': '存款业务开立',
    'E0008': '存款业务到期',
    'E0009': '存款账户开通',
    'E0010': '渠道类签约',
    'E0011': '支付渠道签约',
    'E0012': '代收付业务签约',
    'E0013': '收单开立',
    'E0014': '收单交易',
    'E0015': '理财购入'
}

# 产品类别映射
PRODUCT_CATEGORY_MAPPING = {
    'D': '储蓄类',
    'C': '信贷类',
    'A': '理财类',
    'N': '渠道类',
    'P': '支付类'
}

# 产品类别详细描述
PRODUCT_CATEGORY_DESC = {
    'D': '储蓄类产品（活期存款、定期存款、大额存单等）',
    'C': '信贷类产品（消费贷、经营贷、信用卡等）',
    'A': '理财类产品（稳健型理财、进取型理财、基金等）',
    'N': '渠道类产品（手机银行、网上银行、微信银行等）',
    'P': '支付类产品（代扣代缴、快捷支付、收单等）'
}


class ReLandDataProcessor:
    """
    ReLand 数据处理器
    
    将原始金融数据转换为 ReLand 框架所需的格式
    """
    
    def __init__(
        self,
        cust_file: str,
        event_file: str,
        product_file: str,
        output_dir: str = './data/processed/',
        random_state: int = 42
    ):
        """
        初始化数据处理器
        
        Args:
            cust_file: 客户数据文件路径 (CSV)
            event_file: 事件数据文件路径 (CSV)
            product_file: 产品数据文件路径 (Excel, 多sheet)
            output_dir: 输出目录
            random_state: 随机种子
        """
        self.cust_file = cust_file
        self.event_file = event_file
        self.product_file = product_file
        self.output_dir = output_dir
        self.random_state = random_state
        
        # 数据容器
        self.cust_df: Optional[pd.DataFrame] = None
        self.event_df: Optional[pd.DataFrame] = None
        self.product_dfs: Dict[str, pd.DataFrame] = {}
        
        # 处理结果
        self.user_profiles: Dict[str, str] = {}
        self.user_behaviors: Dict[str, List[Dict]] = {}
        self.user_behavior_texts: Dict[str, str] = {}
        self.product_texts: Dict[str, str] = {}
        self.user_embeddings: Optional[np.ndarray] = None
        
        # ID映射
        self.user_to_idx: Dict[str, int] = {}
        self.idx_to_user: Dict[int, str] = {}
        self.product_to_idx: Dict[str, int] = {}
        self.idx_to_product: Dict[int, str] = {}
        
        # 统计信息
        self.stats = {}
        
        np.random.seed(random_state)
        
    # ==================== 数据加载 ====================
    
    def load_raw_data(self) -> None:
        """加载所有原始数据"""
        print("=" * 80)
        print("Step 1: 加载原始数据")
        print("=" * 80)
        
        # 1. 加载客户数据
        self._load_customer_data()
        
        # 2. 加载事件数据
        self._load_event_data()
        
        # 3. 加载产品数据
        self._load_product_data()
        
        # 4. 打印统计信息
        self._print_data_stats()
        
    def _load_customer_data(self) -> None:
        """加载并清洗客户数据"""
        print("\n📁 加载客户数据...")
        
        self.cust_df = pd.read_csv(self.cust_file)
        print(f"  原始记录数: {len(self.cust_df):,}")
        
        # 清洗缺失值标记
        missing_markers = ['#######', '########', '#', '', ' ', 'NULL', 'null', 'None', 'nan']
        for marker in missing_markers:
            self.cust_df.replace(marker, np.nan, inplace=True)
        
        # 处理出生年月 -> 年龄
        self.cust_df['birth_year'] = pd.to_numeric(
            self.cust_df['birth_ym'].astype(str).str[:4], 
            errors='coerce'
        )
        self.cust_df['age'] = 2024 - self.cust_df['birth_year']
        
        # 异常年龄处理
        self.cust_df.loc[
            (self.cust_df['age'] < 18) | (self.cust_df['age'] > 100), 
            'age'
        ] = np.nan
        
        # 缺失值填充
        self.cust_df['age'].fillna(self.cust_df['age'].median(), inplace=True)
        self.cust_df['gender'].fillna('U', inplace=True)
        self.cust_df['loc_cd'].fillna('000', inplace=True)
        self.cust_df['edu_bg'].fillna(0, inplace=True)
        self.cust_df['marriage_situ_cd'].fillna(0, inplace=True)
        
        # 转换数据类型
        self.cust_df['edu_bg'] = self.cust_df['edu_bg'].astype(int)
        self.cust_df['marriage_situ_cd'] = self.cust_df['marriage_situ_cd'].astype(int)
        self.cust_df['age'] = self.cust_df['age'].astype(int)
        
        # 处理开户日期
        self.cust_df['init_dt'] = pd.to_datetime(self.cust_df['init_dt'], errors='coerce')
        self.cust_df['account_years'] = (
            (pd.Timestamp('2024-12-31') - self.cust_df['init_dt']).dt.days / 365
        ).fillna(0).astype(int)
        
        # 年龄分组
        self.cust_df['age_group'] = pd.cut(
            self.cust_df['age'],
            bins=[0, 25, 35, 45, 55, 65, 100],
            labels=['青年(18-25)', '青壮年(26-35)', '中青年(36-45)', 
                   '中年(46-55)', '中老年(56-65)', '老年(65+)']
        )
        
        print(f"  ✓ 清洗后记录数: {len(self.cust_df):,}")
        
    def _load_event_data(self) -> None:
        """加载并处理事件数据"""
        print("\n📁 加载事件数据...")
        
        self.event_df = pd.read_csv(self.event_file)
        print(f"  原始记录数: {len(self.event_df):,}")
        
        # 处理日期
        self.event_df['event_date'] = pd.to_datetime(
            self.event_df['event_date'], 
            errors='coerce'
        )
        
        # 排序
        self.event_df = self.event_df.sort_values(['cust_no', 'event_date'])
        
        # 提取产品类别 (从prod_id首字母)
        self.event_df['product_category'] = self.event_df['prod_id'].str[0]
        
        # 标记成功事件 (A=开立, B=开通)
        self.event_df['is_success'] = self.event_df['event_type'].isin(['A', 'B'])
        
        print(f"  ✓ 处理后记录数: {len(self.event_df):,}")
        print(f"  ✓ 涉及用户数: {self.event_df['cust_no'].nunique():,}")
        print(f"  ✓ 涉及产品数: {self.event_df['prod_id'].nunique():,}")
        
    def _load_product_data(self) -> None:
        """加载产品属性数据 (多sheet Excel)"""
        print("\n📁 加载产品数据...")
        
        # 读取所有sheet
        xlsx = pd.ExcelFile(self.product_file)
        sheet_names = xlsx.sheet_names
        
        print(f"  发现 {len(sheet_names)} 个产品类别sheet")
        
        for sheet_name in sheet_names:
            df = pd.read_excel(self.product_file, sheet_name=sheet_name)
            
            # 识别产品类别
            category = sheet_name[0].upper() if sheet_name else 'U'
            if category in ['D', 'C', 'A', 'N', 'P']:
                self.product_dfs[category] = df
                print(f"    ✓ {category}类产品: {len(df)} 个")
            else:
                # 尝试从数据中识别
                if 'prod_id' in df.columns and len(df) > 0:
                    first_prod = str(df['prod_id'].iloc[0])
                    if first_prod and first_prod[0] in ['D', 'C', 'A', 'N', 'P']:
                        category = first_prod[0]
                        self.product_dfs[category] = df
                        print(f"    ✓ {category}类产品: {len(df)} 个")
                        
    def _print_data_stats(self) -> None:
        """打印数据统计信息"""
        print("\n📊 数据统计:")
        print(f"  客户总数: {len(self.cust_df):,}")
        print(f"  事件总数: {len(self.event_df):,}")
        
        # 事件类型分布
        print("\n  事件类型分布:")
        for event_type, count in self.event_df['event_type'].value_counts().items():
            type_name = EVENT_TYPE_MAPPING.get(event_type, event_type)
            pct = count / len(self.event_df) * 100
            print(f"    {type_name} ({event_type}): {count:,} ({pct:.1f}%)")
            
        # 产品类别分布
        print("\n  产品类别分布:")
        for cat, count in self.event_df['product_category'].value_counts().items():
            cat_name = PRODUCT_CATEGORY_MAPPING.get(cat, cat)
            pct = count / len(self.event_df) * 100
            print(f"    {cat_name} ({cat}): {count:,} ({pct:.1f}%)")
            
        # 用户交互统计
        user_event_counts = self.event_df.groupby('cust_no').size()
        print("\n  用户交互统计:")
        print(f"    有交互的用户: {len(user_event_counts):,}")
        print(f"    平均交互数: {user_event_counts.mean():.2f}")
        print(f"    最大交互数: {user_event_counts.max()}")
        
        self.stats['n_users'] = len(self.cust_df)
        self.stats['n_events'] = len(self.event_df)
        self.stats['n_users_with_events'] = len(user_event_counts)
        self.stats['avg_events_per_user'] = user_event_counts.mean()
        
    # ==================== 用户画像文本化 ====================
    
    def process_user_profiles(self) -> Dict[str, str]:
        """
        将用户属性转换为自然语言描述
        
        Returns:
            Dict[cust_no, profile_text]
        """
        print("\n" + "=" * 80)
        print("Step 2: 用户画像文本化")
        print("=" * 80)
        
        self.user_profiles = {}
        
        for _, row in tqdm(self.cust_df.iterrows(), total=len(self.cust_df), 
                          desc="生成用户画像"):
            cust_no = str(row['cust_no'])
            
            # 构建画像文本
            age = int(row['age'])
            gender = GENDER_MAPPING.get(row['gender'], '未知')
            edu = EDU_MAPPING.get(int(row['edu_bg']), '未知')
            marriage = MARRIAGE_MAPPING.get(int(row['marriage_situ_cd']), '未知')
            account_years = int(row['account_years'])
            loc_cd = str(row['loc_cd'])
            age_group = str(row['age_group']) if pd.notna(row['age_group']) else '未知'
            
            profile = (
                f"{age}岁{gender}，"
                f"{edu}学历，"
                f"婚姻状况{marriage}，"
                f"开户{account_years}年，"
                f"所在区域{loc_cd}"
            )
            
            self.user_profiles[cust_no] = profile
            
        print(f"\n✓ 已生成 {len(self.user_profiles):,} 个用户画像")
        
        # 示例展示
        print("\n📝 示例用户画像:")
        sample_users = list(self.user_profiles.keys())[:3]
        for user in sample_users:
            print(f"  {user}: {self.user_profiles[user]}")
            
        return self.user_profiles
    
    # ==================== 行为序列构建 ====================
    
    def process_behaviors(self) -> Tuple[Dict[str, List[Dict]], Dict[str, str]]:
        """
        构建用户行为序列并文本化
        
        Returns:
            (user_behaviors, user_behavior_texts)
            - user_behaviors: {cust_no: [{prod_id, event_type, date, category}, ...]}
            - user_behavior_texts: {cust_no: "行为描述文本"}
        """
        print("\n" + "=" * 80)
        print("Step 3: 用户行为序列构建")
        print("=" * 80)
        
        self.user_behaviors = {}
        self.user_behavior_texts = {}
        
        # 按用户分组处理
        for cust_no, group in tqdm(self.event_df.groupby('cust_no'), 
                                   desc="构建行为序列"):
            cust_no = str(cust_no)
            
            # 构建行为序列
            behaviors = []
            for _, row in group.iterrows():
                behavior = {
                    'prod_id': str(row['prod_id']),
                    'event_type': row['event_type'],
                    'event_type_name': EVENT_TYPE_MAPPING.get(row['event_type'], row['event_type']),
                    'event_date': row['event_date'].strftime('%Y-%m') if pd.notna(row['event_date']) else 'unknown',
                    'category': row['product_category'],
                    'category_name': PRODUCT_CATEGORY_MAPPING.get(row['product_category'], '未知'),
                    'is_success': row['is_success']
                }
                behaviors.append(behavior)
                
            self.user_behaviors[cust_no] = behaviors
            
            # 生成行为文本描述
            behavior_text = self._generate_behavior_text(behaviors)
            self.user_behavior_texts[cust_no] = behavior_text
            
        print(f"\n✓ 已处理 {len(self.user_behaviors):,} 个用户的行为序列")
        
        # 统计
        behavior_lengths = [len(b) for b in self.user_behaviors.values()]
        print(f"  平均行为数: {np.mean(behavior_lengths):.2f}")
        print(f"  最大行为数: {max(behavior_lengths)}")
        
        # 示例展示
        print("\n📝 示例行为序列:")
        sample_users = list(self.user_behaviors.keys())[:2]
        for user in sample_users:
            behaviors = self.user_behaviors[user][:3]  # 只显示前3个
            print(f"\n  用户 {user}:")
            for b in behaviors:
                print(f"    {b['event_date']}: {b['event_type_name']}{b['category_name']}产品({b['prod_id']})")
            print(f"  行为描述: {self.user_behavior_texts[user][:100]}...")
            
        return self.user_behaviors, self.user_behavior_texts
    
    def _generate_behavior_text(self, behaviors: List[Dict]) -> str:
        """
        将行为序列转换为自然语言描述
        """
        if not behaviors:
            return "暂无金融行为记录"
        
        # 只关注成功事件(开立/开通)
        success_behaviors = [b for b in behaviors if b['is_success']]
        
        if not success_behaviors:
            return "暂无成功办理的金融产品"
        
        # 按类别统计
        category_stats = defaultdict(list)
        for b in success_behaviors:
            category_stats[b['category_name']].append(b)
            
        # 生成文本
        text_parts = []
        
        # 总体描述
        text_parts.append(f"共成功办理{len(success_behaviors)}个金融产品")
        
        # 各类别描述
        for cat_name, cat_behaviors in category_stats.items():
            prods = [b['prod_id'] for b in cat_behaviors]
            dates = [b['event_date'] for b in cat_behaviors]
            
            if len(prods) == 1:
                text_parts.append(f"{dates[0]}办理了{cat_name}产品({prods[0]})")
            else:
                text_parts.append(f"办理了{len(prods)}个{cat_name}产品")
        
        # 时间跨度
        dates = [b['event_date'] for b in success_behaviors if b['event_date'] != 'unknown']
        if dates:
            first_date = min(dates)
            last_date = max(dates)
            if first_date != last_date:
                text_parts.append(f"时间跨度从{first_date}到{last_date}")
                
        return "，".join(text_parts)
    
    # ==================== 产品属性文本化 ====================
    
    def process_products(self) -> Dict[str, str]:
        """
        将产品属性转换为自然语言描述
        
        Returns:
            Dict[prod_id, product_text]
        """
        print("\n" + "=" * 80)
        print("Step 4: 产品属性文本化")
        print("=" * 80)
        
        self.product_texts = {}
        
        for category, df in self.product_dfs.items():
            cat_name = PRODUCT_CATEGORY_MAPPING.get(category, category)
            print(f"\n处理{cat_name}产品 ({category})...")
            
            for _, row in df.iterrows():
                prod_id = str(row.get('prod_id', ''))
                if not prod_id:
                    continue
                    
                # 构建产品描述
                product_text = self._build_product_text(row, category, cat_name)
                self.product_texts[prod_id] = product_text
                
        # 对于事件中出现但产品表中没有的产品,生成基础描述
        all_prod_ids = set(self.event_df['prod_id'].unique())
        missing_prods = all_prod_ids - set(self.product_texts.keys())
        
        print(f"\n补充 {len(missing_prods)} 个缺失产品描述...")
        for prod_id in missing_prods:
            prod_id = str(prod_id)
            category = prod_id[0] if prod_id else 'U'
            cat_name = PRODUCT_CATEGORY_MAPPING.get(category, '未知类')
            self.product_texts[prod_id] = f"{cat_name}产品(ID:{prod_id})"
            
        print(f"\n✓ 已生成 {len(self.product_texts):,} 个产品描述")
        
        # 示例展示
        print("\n📝 示例产品描述:")
        sample_prods = list(self.product_texts.keys())[:5]
        for prod in sample_prods:
            print(f"  {prod}: {self.product_texts[prod]}")
            
        return self.product_texts
    
    def _build_product_text(self, row: pd.Series, category: str, cat_name: str) -> str:
        """构建单个产品的文本描述"""
        prod_id = str(row.get('prod_id', ''))
        
        text_parts = [f"{cat_name}产品"]
        
        # 检查是否为新产品
        if row.get('new_flag', 0) == 1:
            text_parts[0] = f"{cat_name}新产品"
            
        # 产品名称
        name_cols = ['prod_name', 'name', '产品名称', '名称']
        for col in name_cols:
            if col in row and pd.notna(row[col]):
                text_parts.append(f"名称:{row[col]}")
                break
                
        # 期限
        term_cols = ['term', 'event_term', '期限', '产品期限']
        for col in term_cols:
            if col in row and pd.notna(row[col]):
                text_parts.append(f"期限:{row[col]}")
                break
                
        # 利率
        rate_cols = ['rate', 'event_rate', '利率', '利率分段']
        for col in rate_cols:
            if col in row and pd.notna(row[col]):
                text_parts.append(f"利率:{row[col]}")
                break
                
        # 目标客群
        target_cols = ['target', 'target_group', '目标客群', '客群']
        for col in target_cols:
            if col in row and pd.notna(row[col]):
                text_parts.append(f"面向:{row[col]}")
                break
                
        # 产品ID
        text_parts.append(f"ID:{prod_id}")
        
        return "，".join(text_parts)
    
    # ==================== 用户嵌入生成 ====================
    
    def build_user_embeddings(self, embed_dim: int = 96) -> np.ndarray:
        """
        构建用户嵌入向量
        
        基于用户属性和行为特征构建稠密向量表示
        用于种子用户聚类和相似度检索
        
        Args:
            embed_dim: 嵌入维度 (默认96 = 32属性 + 32行为 + 32产品类别)
            
        Returns:
            user_embeddings: np.ndarray of shape (n_users, embed_dim)
        """
        print("\n" + "=" * 80)
        print("Step 5: 用户嵌入生成")
        print("=" * 80)
        
        # 构建ID映射
        all_users = list(self.cust_df['cust_no'].astype(str))
        self.user_to_idx = {user: idx for idx, user in enumerate(all_users)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        
        all_products = list(self.event_df['prod_id'].astype(str).unique())
        self.product_to_idx = {prod: idx for idx, prod in enumerate(all_products)}
        self.idx_to_product = {idx: prod for prod, idx in self.product_to_idx.items()}
        
        n_users = len(all_users)
        
        # 初始化嵌入矩阵
        # 分配: 属性特征(32) + 行为特征(32) + 产品类别特征(32) = 96
        attr_dim = 32
        behavior_dim = 32
        category_dim = 32
        
        self.user_embeddings = np.zeros((n_users, embed_dim), dtype=np.float32)
        
        print(f"\n构建 {n_users:,} 个用户的嵌入向量 (维度: {embed_dim})")
        
        # 1. 属性特征编码
        print("\n  1. 编码用户属性特征...")
        attr_features = self._encode_user_attributes(all_users, attr_dim)
        self.user_embeddings[:, :attr_dim] = attr_features
        
        # 2. 行为特征编码
        print("  2. 编码用户行为特征...")
        behavior_features = self._encode_user_behaviors(all_users, behavior_dim)
        self.user_embeddings[:, attr_dim:attr_dim+behavior_dim] = behavior_features
        
        # 3. 产品类别特征编码
        print("  3. 编码产品类别特征...")
        category_features = self._encode_product_categories(all_users, category_dim)
        self.user_embeddings[:, attr_dim+behavior_dim:] = category_features
        
        # 归一化
        print("  4. L2归一化...")
        norms = np.linalg.norm(self.user_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # 避免除零
        self.user_embeddings = self.user_embeddings / norms
        
        print(f"\n✓ 用户嵌入生成完成")
        print(f"  形状: {self.user_embeddings.shape}")
        print(f"  非零用户: {(np.abs(self.user_embeddings).sum(axis=1) > 0.01).sum():,}")
        
        return self.user_embeddings
    
    def _encode_user_attributes(self, users: List[str], dim: int) -> np.ndarray:
        """编码用户属性特征"""
        n_users = len(users)
        features = np.zeros((n_users, dim), dtype=np.float32)
        
        # 创建用户属性字典
        cust_dict = self.cust_df.set_index(self.cust_df['cust_no'].astype(str)).to_dict('index')
        
        for idx, user in enumerate(tqdm(users, desc="    属性编码")):
            if user not in cust_dict:
                continue
                
            row = cust_dict[user]
            
            feat_idx = 0
            
            # 年龄 (归一化)
            age = row.get('age', 40)
            features[idx, feat_idx] = (age - 18) / 82  # 归一化到0-1
            feat_idx += 1
            
            # 性别 (one-hot, 3维)
            gender = row.get('gender', 'U')
            gender_map = {'M': 0, 'F': 1, 'U': 2}
            if gender in gender_map:
                features[idx, feat_idx + gender_map[gender]] = 1.0
            feat_idx += 3
            
            # 学历 (one-hot, 8维)
            edu = int(row.get('edu_bg', 0))
            if 0 <= edu < 8:
                features[idx, feat_idx + edu] = 1.0
            feat_idx += 8
            
            # 婚姻状况 (one-hot, 5维)
            marriage = int(row.get('marriage_situ_cd', 0))
            if 0 <= marriage < 5:
                features[idx, feat_idx + marriage] = 1.0
            feat_idx += 5
            
            # 开户年限 (归一化)
            years = row.get('account_years', 0)
            features[idx, feat_idx] = min(years / 20.0, 1.0)  # 归一化到0-1
            feat_idx += 1
            
            # 区域编码 (哈希到剩余维度)
            loc = str(row.get('loc_cd', '000'))
            loc_hash = hash(loc) % (dim - feat_idx)
            features[idx, feat_idx + loc_hash] = 1.0
            
        return features
    
    def _encode_user_behaviors(self, users: List[str], dim: int) -> np.ndarray:
        """编码用户行为特征"""
        n_users = len(users)
        features = np.zeros((n_users, dim), dtype=np.float32)
        
        for idx, user in enumerate(tqdm(users, desc="    行为编码")):
            if user not in self.user_behaviors:
                continue
                
            behaviors = self.user_behaviors[user]
            if not behaviors:
                continue
                
            feat_idx = 0
            
            # 总交互次数 (归一化)
            total_interactions = len(behaviors)
            features[idx, feat_idx] = min(total_interactions / 20.0, 1.0)
            feat_idx += 1
            
            # 成功交互次数 (归一化)
            success_count = sum(1 for b in behaviors if b['is_success'])
            features[idx, feat_idx] = min(success_count / 10.0, 1.0)
            feat_idx += 1
            
            # 成功率
            features[idx, feat_idx] = success_count / max(total_interactions, 1)
            feat_idx += 1
            
            # 交互时间跨度 (月份数)
            dates = [b['event_date'] for b in behaviors if b['event_date'] != 'unknown']
            if dates:
                try:
                    date_objs = [datetime.strptime(d, '%Y-%m') for d in dates]
                    span_months = (max(date_objs) - min(date_objs)).days / 30
                    features[idx, feat_idx] = min(span_months / 12.0, 1.0)
                except:
                    pass
            feat_idx += 1
            
            # 最近活跃度 (最后交互距今月数的倒数)
            if dates:
                try:
                    last_date = max(dates)
                    last_dt = datetime.strptime(last_date, '%Y-%m')
                    months_ago = (datetime(2024, 12, 1) - last_dt).days / 30
                    features[idx, feat_idx] = max(1 - months_ago / 12.0, 0)
                except:
                    pass
            feat_idx += 1
            
            # 不同产品数量
            unique_products = len(set(b['prod_id'] for b in behaviors))
            features[idx, feat_idx] = min(unique_products / 10.0, 1.0)
            feat_idx += 1
            
            # 不同产品类别数量
            unique_categories = len(set(b['category'] for b in behaviors))
            features[idx, feat_idx] = unique_categories / 5.0
            feat_idx += 1
            
            # 剩余维度用于行为序列的简单哈希编码
            for b in behaviors[:5]:  # 最多前5个行为
                prod_hash = hash(b['prod_id']) % (dim - feat_idx)
                features[idx, feat_idx + prod_hash] += 0.2
                
        return features
    
    def _encode_product_categories(self, users: List[str], dim: int) -> np.ndarray:
        """编码用户的产品类别偏好"""
        n_users = len(users)
        features = np.zeros((n_users, dim), dtype=np.float32)
        
        # 前5维固定为 D/C/A/N/P 类别计数
        category_order = ['D', 'C', 'A', 'N', 'P']
        
        for idx, user in enumerate(tqdm(users, desc="    类别编码")):
            if user not in self.user_behaviors:
                continue
                
            behaviors = self.user_behaviors[user]
            success_behaviors = [b for b in behaviors if b['is_success']]
            
            if not success_behaviors:
                continue
                
            # 各类别计数
            category_counts = defaultdict(int)
            for b in success_behaviors:
                category_counts[b['category']] += 1
                
            total = sum(category_counts.values())
            
            # 编码类别比例
            for i, cat in enumerate(category_order):
                if i < dim:
                    features[idx, i] = category_counts.get(cat, 0) / max(total, 1)
                    
            # 类别多样性
            if 5 < dim:
                features[idx, 5] = len(category_counts) / 5.0
                
            # 主要类别 (one-hot)
            if category_counts and 6 + 5 <= dim:
                main_cat = max(category_counts, key=category_counts.get)
                main_idx = category_order.index(main_cat) if main_cat in category_order else 0
                features[idx, 6 + main_idx] = 1.0
                
            # 剩余维度用于产品ID哈希
            feat_idx = 11
            for b in success_behaviors[:5]:
                if feat_idx >= dim:
                    break
                prod_hash = hash(b['prod_id']) % (dim - feat_idx)
                features[idx, feat_idx + prod_hash] += 0.2
                
        return features
    
    # ==================== 保存数据 ====================
    
    def save_processed_data(self) -> None:
        """保存所有处理后的数据"""
        print("\n" + "=" * 80)
        print("Step 6: 保存处理后的数据")
        print("=" * 80)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 1. 保存用户画像
        print("\n💾 保存用户画像...")
        with open(f'{self.output_dir}/user_profiles.json', 'w', encoding='utf-8') as f:
            json.dump(self.user_profiles, f, ensure_ascii=False, indent=2)
        print(f"  ✓ user_profiles.json ({len(self.user_profiles):,} 条)")
        
        # 2. 保存用户行为序列
        print("\n💾 保存用户行为序列...")
        with open(f'{self.output_dir}/user_behaviors.json', 'w', encoding='utf-8') as f:
            json.dump(self.user_behaviors, f, ensure_ascii=False, indent=2)
        print(f"  ✓ user_behaviors.json ({len(self.user_behaviors):,} 条)")
        
        # 3. 保存用户行为文本
        print("\n💾 保存用户行为文本...")
        with open(f'{self.output_dir}/user_behavior_texts.json', 'w', encoding='utf-8') as f:
            json.dump(self.user_behavior_texts, f, ensure_ascii=False, indent=2)
        print(f"  ✓ user_behavior_texts.json ({len(self.user_behavior_texts):,} 条)")
        
        # 4. 保存产品描述
        print("\n💾 保存产品描述...")
        with open(f'{self.output_dir}/product_texts.json', 'w', encoding='utf-8') as f:
            json.dump(self.product_texts, f, ensure_ascii=False, indent=2)
        print(f"  ✓ product_texts.json ({len(self.product_texts):,} 条)")
        
        # 5. 保存用户嵌入
        print("\n💾 保存用户嵌入...")
        if self.user_embeddings is not None:
            np.save(f'{self.output_dir}/user_embeddings.npy', self.user_embeddings)
            print(f"  ✓ user_embeddings.npy {self.user_embeddings.shape}")
        
        # 6. 保存ID映射
        print("\n💾 保存ID映射...")
        mappings = {
            'user_to_idx': self.user_to_idx,
            'idx_to_user': {str(k): v for k, v in self.idx_to_user.items()},
            'product_to_idx': self.product_to_idx,
            'idx_to_product': {str(k): v for k, v in self.idx_to_product.items()},
            'n_users': len(self.user_to_idx),
            'n_products': len(self.product_to_idx)
        }
        with open(f'{self.output_dir}/id_mappings.json', 'w', encoding='utf-8') as f:
            json.dump(mappings, f, ensure_ascii=False, indent=2)
        print(f"  ✓ id_mappings.json")
        
        # 7. 保存统计报告
        print("\n💾 保存统计报告...")
        self._save_report()
        
        print(f"\n✅ 所有数据已保存到 {self.output_dir}")
        
    def _save_report(self) -> None:
        """保存统计报告"""
        report_path = f'{self.output_dir}/data_report.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("ReLand 数据处理报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("【数据概览】\n")
            f.write("-" * 60 + "\n")
            for key, value in self.stats.items():
                f.write(f"  {key}: {value:,}\n")
            f.write("\n")
            
            f.write("【输出文件】\n")
            f.write("-" * 60 + "\n")
            f.write(f"  用户画像: {len(self.user_profiles):,} 条\n")
            f.write(f"  用户行为: {len(self.user_behaviors):,} 条\n")
            f.write(f"  产品描述: {len(self.product_texts):,} 条\n")
            if self.user_embeddings is not None:
                f.write(f"  用户嵌入: {self.user_embeddings.shape}\n")
            f.write("\n")
            
            f.write("【用户交互分布】\n")
            f.write("-" * 60 + "\n")
            behavior_lengths = [len(b) for b in self.user_behaviors.values()]
            if behavior_lengths:
                f.write(f"  有行为用户: {len(behavior_lengths):,}\n")
                f.write(f"  平均行为数: {np.mean(behavior_lengths):.2f}\n")
                f.write(f"  中位数: {np.median(behavior_lengths):.0f}\n")
                f.write(f"  最大值: {max(behavior_lengths)}\n")
                
        print(f"  ✓ data_report.txt")
        
    # ==================== 完整流程 ====================
    
    def run_pipeline(self, embed_dim: int = 96) -> Dict[str, Any]:
        """
        运行完整的数据处理流程
        
        Args:
            embed_dim: 用户嵌入维度
            
        Returns:
            处理结果字典
        """
        print("\n" + "🚀" * 40)
        print("ReLand 数据处理流程")
        print("🚀" * 40)
        
        # 1. 加载原始数据
        self.load_raw_data()
        
        # 2. 用户画像文本化
        self.process_user_profiles()
        
        # 3. 行为序列构建
        self.process_behaviors()
        
        # 4. 产品属性文本化
        self.process_products()
        
        # 5. 用户嵌入生成
        self.build_user_embeddings(embed_dim=embed_dim)
        
        # 6. 保存数据
        self.save_processed_data()
        
        print("\n" + "=" * 80)
        print("✅ 数据处理流程完成！")
        print("=" * 80)
        
        print("\n下一步：")
        print("  运行种子用户采样: python scripts/02_sample_seed_users.py")
        
        return {
            'user_profiles': self.user_profiles,
            'user_behaviors': self.user_behaviors,
            'user_behavior_texts': self.user_behavior_texts,
            'product_texts': self.product_texts,
            'user_embeddings': self.user_embeddings,
            'user_to_idx': self.user_to_idx,
            'product_to_idx': self.product_to_idx,
            'stats': self.stats
        }


# ==================== 便捷函数 ====================

def load_processed_data(data_dir: str = './data/processed/') -> Dict[str, Any]:
    """
    加载已处理的数据
    
    Args:
        data_dir: 数据目录
        
    Returns:
        处理结果字典
    """
    print(f"加载处理后的数据: {data_dir}")
    
    result = {}
    
    # 加载JSON文件
    json_files = [
        'user_profiles', 'user_behaviors', 'user_behavior_texts', 
        'product_texts', 'id_mappings'
    ]
    
    for name in json_files:
        path = f'{data_dir}/{name}.json'
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                result[name] = json.load(f)
            print(f"  ✓ {name}: {len(result[name]):,} 条")
        else:
            print(f"  ✗ {name}: 文件不存在")
            
    # 加载嵌入
    embed_path = f'{data_dir}/user_embeddings.npy'
    if os.path.exists(embed_path):
        result['user_embeddings'] = np.load(embed_path)
        print(f"  ✓ user_embeddings: {result['user_embeddings'].shape}")
    else:
        print(f"  ✗ user_embeddings: 文件不存在")
        
    return result


# ==================== 命令行入口 ====================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='ReLand 数据处理')
    parser.add_argument('--cust_file', type=str, required=True, help='客户数据文件路径')
    parser.add_argument('--event_file', type=str, required=True, help='事件数据文件路径')
    parser.add_argument('--product_file', type=str, required=True, help='产品数据文件路径')
    parser.add_argument('--output_dir', type=str, default='./data/processed/', help='输出目录')
    parser.add_argument('--embed_dim', type=int, default=96, help='用户嵌入维度')
    parser.add_argument('--random_state', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    processor = ReLandDataProcessor(
        cust_file=args.cust_file,
        event_file=args.event_file,
        product_file=args.product_file,
        output_dir=args.output_dir,
        random_state=args.random_state
    )
    
    processor.run_pipeline(embed_dim=args.embed_dim)
