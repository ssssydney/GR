#!/usr/bin/env python3
"""
ReLand 种子用户采样模块
=====================

功能:
1. 代表性采样 (Representativeness-aware Sampling)
   - K-Means聚类
   - 按簇大小比例采样
   
2. 重要性采样 (Importance-aware Sampling)
   - 按交互数量计算采样概率
   - 伯努利采样
   
3. 多样性采样 (Diversity-aware Sampling)
   - 确保各产品类别都有代表

输出:
- seed_users: List[str] 种子用户ID列表
- seed_embeddings: np.ndarray 种子用户嵌入
- cluster_assignments: Dict[str, int] 用户聚类归属
"""

import numpy as np
from sklearn.cluster import KMeans
from collections import defaultdict
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional, Set
import json
import os


class SeedUserSampler:
    """
    自适应种子用户采样器
    
    结合代表性、重要性和多样性采样策略
    从全量用户中选择能够代表整体分布的种子用户
    """
    
    def __init__(
        self,
        user_embeddings: np.ndarray,
        user_to_idx: Dict[str, int],
        user_behaviors: Dict[str, List[Dict]],
        n_clusters: int = 500,
        random_state: int = 42
    ):
        """
        初始化采样器
        
        Args:
            user_embeddings: 用户嵌入矩阵 (n_users, embed_dim)
            user_to_idx: 用户ID到索引的映射
            user_behaviors: 用户行为序列 {cust_no: [{prod_id, event_type, ...}, ...]}
            n_clusters: K-Means聚类数
            random_state: 随机种子
        """
        self.user_embeddings = user_embeddings
        self.user_to_idx = user_to_idx
        self.idx_to_user = {v: k for k, v in user_to_idx.items()}
        self.user_behaviors = user_behaviors
        self.n_clusters = n_clusters
        self.random_state = random_state
        
        self.n_users = len(user_to_idx)
        self.embed_dim = user_embeddings.shape[1]
        
        # 采样结果
        self.cluster_labels: Optional[np.ndarray] = None
        self.cluster_centers: Optional[np.ndarray] = None
        self.seed_users: List[str] = []
        self.seed_indices: List[int] = []
        
        np.random.seed(random_state)
        
    def cluster_users(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        对用户进行K-Means聚类
        
        Returns:
            (cluster_labels, cluster_centers)
        """
        print(f"\n🔷 K-Means聚类 (K={self.n_clusters})...")
        
        # 过滤掉全零向量
        valid_mask = np.abs(self.user_embeddings).sum(axis=1) > 1e-6
        valid_indices = np.where(valid_mask)[0]
        valid_embeddings = self.user_embeddings[valid_mask]
        
        print(f"  有效用户数: {len(valid_indices):,} / {self.n_users:,}")
        
        # 调整聚类数
        actual_n_clusters = min(self.n_clusters, len(valid_indices) // 10)
        actual_n_clusters = max(actual_n_clusters, 10)  # 至少10个簇
        
        print(f"  实际聚类数: {actual_n_clusters}")
        
        # K-Means聚类
        kmeans = KMeans(
            n_clusters=actual_n_clusters,
            random_state=self.random_state,
            n_init=10,
            max_iter=300
        )
        
        valid_labels = kmeans.fit_predict(valid_embeddings)
        
        # 将标签映射回全量用户
        self.cluster_labels = np.full(self.n_users, -1, dtype=int)
        self.cluster_labels[valid_indices] = valid_labels
        self.cluster_centers = kmeans.cluster_centers_
        
        # 统计各簇大小
        unique, counts = np.unique(valid_labels, return_counts=True)
        print(f"  簇大小范围: [{counts.min()}, {counts.max()}]")
        print(f"  平均簇大小: {counts.mean():.1f}")
        
        return self.cluster_labels, self.cluster_centers
    
    def representativeness_sampling(self, n_samples: int) -> Set[int]:
        """
        代表性采样: 从每个簇中按比例采样
        
        Args:
            n_samples: 目标采样数量
            
        Returns:
            采样的用户索引集合
        """
        print(f"\n🔷 代表性采样 (目标: {n_samples})...")
        
        if self.cluster_labels is None:
            self.cluster_users()
        
        sampled_indices = set()
        
        # 统计各簇大小
        cluster_sizes = defaultdict(list)
        for idx, label in enumerate(self.cluster_labels):
            if label >= 0:  # 排除无效用户
                cluster_sizes[label].append(idx)
        
        total_valid = sum(len(v) for v in cluster_sizes.values())
        
        # 按簇大小比例分配采样数
        for cluster_id, members in cluster_sizes.items():
            # 该簇应采样数量
            cluster_n = max(1, int(n_samples * len(members) / total_valid))
            cluster_n = min(cluster_n, len(members))
            
            # 计算与簇中心的距离
            member_embeddings = self.user_embeddings[members]
            center = self.cluster_centers[cluster_id]
            distances = np.linalg.norm(member_embeddings - center, axis=1)
            
            # 优先选择靠近中心的用户
            sorted_indices = np.argsort(distances)
            selected = [members[i] for i in sorted_indices[:cluster_n]]
            sampled_indices.update(selected)
        
        print(f"  采样用户数: {len(sampled_indices)}")
        return sampled_indices
    
    def importance_sampling(self, n_samples: int) -> Set[int]:
        """
        重要性采样: 按交互数量加权采样
        
        交互越多的用户，其行为模式越可靠
        
        Args:
            n_samples: 目标采样数量
            
        Returns:
            采样的用户索引集合
        """
        print(f"\n🔷 重要性采样 (目标: {n_samples})...")
        
        # 计算每个用户的交互数
        interaction_counts = np.zeros(self.n_users)
        
        for user_id, behaviors in self.user_behaviors.items():
            if user_id in self.user_to_idx:
                idx = self.user_to_idx[user_id]
                # 只计算成功事件
                success_count = sum(1 for b in behaviors if b.get('is_success', False))
                interaction_counts[idx] = success_count
        
        # 计算采样概率
        total_interactions = interaction_counts.sum()
        if total_interactions == 0:
            print("  ⚠️ 警告: 所有用户交互数为0，使用均匀采样")
            probs = np.ones(self.n_users) / self.n_users
        else:
            probs = interaction_counts / total_interactions
        
        # 伯努利采样
        sampled_indices = set()
        
        # 调整采样概率使期望采样数接近目标
        scale_factor = n_samples / max(probs.sum() * self.n_users, 1)
        adjusted_probs = np.minimum(probs * scale_factor * 3, 1.0)  # 放大概率
        
        for idx in range(self.n_users):
            if np.random.random() < adjusted_probs[idx]:
                sampled_indices.add(idx)
                if len(sampled_indices) >= n_samples:
                    break
        
        # 如果采样不足，从高交互用户中补充
        if len(sampled_indices) < n_samples:
            sorted_indices = np.argsort(-interaction_counts)
            for idx in sorted_indices:
                if idx not in sampled_indices:
                    sampled_indices.add(idx)
                    if len(sampled_indices) >= n_samples:
                        break
        
        print(f"  采样用户数: {len(sampled_indices)}")
        return sampled_indices
    
    def diversity_sampling(self, n_samples: int) -> Set[int]:
        """
        多样性采样: 确保各产品类别都有代表
        
        Args:
            n_samples: 目标采样数量
            
        Returns:
            采样的用户索引集合
        """
        print(f"\n🔷 多样性采样 (目标: {n_samples})...")
        
        # 按产品类别分组用户
        category_users = defaultdict(list)
        
        for user_id, behaviors in self.user_behaviors.items():
            if user_id not in self.user_to_idx:
                continue
                
            idx = self.user_to_idx[user_id]
            categories = set()
            
            for b in behaviors:
                if b.get('is_success', False):
                    cat = b.get('category', '')
                    # 过滤无效类别（空字符串、nan等）
                    if cat and isinstance(cat, str) and cat in ['D', 'C', 'A', 'N', 'P']:
                        categories.add(cat)
            
            for cat in categories:
                category_users[cat].append(idx)
        
        # 过滤掉无效的类别键
        valid_categories = {k: v for k, v in category_users.items() 
                          if isinstance(k, str) and k in ['D', 'C', 'A', 'N', 'P']}
        
        print(f"  产品类别数: {len(valid_categories)}")
        for cat in sorted(valid_categories.keys()):
            print(f"    {cat}类: {len(valid_categories[cat])} 用户")
        
        sampled_indices = set()
        
        # 每个类别采样一定数量
        samples_per_category = max(1, n_samples // max(len(valid_categories), 1))
        
        for cat, users in valid_categories.items():
            n_cat_samples = min(samples_per_category, len(users))
            selected = np.random.choice(users, size=n_cat_samples, replace=False)
            sampled_indices.update(selected.tolist())
        
        print(f"  采样用户数: {len(sampled_indices)}")
        return sampled_indices
    
    def adaptive_sampling(
        self,
        target_n: int,
        repr_weight: float = 0.5,
        impt_weight: float = 0.3,
        divr_weight: float = 0.2
    ) -> List[str]:
        """
        自适应采样: 综合三种采样策略
        
        Args:
            target_n: 目标种子用户数量
            repr_weight: 代表性采样权重
            impt_weight: 重要性采样权重
            divr_weight: 多样性采样权重
            
        Returns:
            种子用户ID列表
        """
        print("\n" + "=" * 70)
        print(f"自适应种子用户采样 (目标: {target_n})")
        print("=" * 70)
        print(f"  权重分配: 代表性={repr_weight}, 重要性={impt_weight}, 多样性={divr_weight}")
        
        # 归一化权重
        total_weight = repr_weight + impt_weight + divr_weight
        repr_weight /= total_weight
        impt_weight /= total_weight
        divr_weight /= total_weight
        
        # 各策略采样数量
        repr_n = int(target_n * repr_weight * 1.5)  # 放大以确保足够
        impt_n = int(target_n * impt_weight * 1.5)
        divr_n = int(target_n * divr_weight * 1.5)
        
        # 执行三种采样
        repr_samples = self.representativeness_sampling(repr_n)
        impt_samples = self.importance_sampling(impt_n)
        divr_samples = self.diversity_sampling(divr_n)
        
        # 合并并去重
        all_samples = repr_samples | impt_samples | divr_samples
        
        print(f"\n📊 采样统计:")
        print(f"  代表性采样: {len(repr_samples)}")
        print(f"  重要性采样: {len(impt_samples)}")
        print(f"  多样性采样: {len(divr_samples)}")
        print(f"  合并后总数: {len(all_samples)}")
        
        # 如果超过目标，进行截断
        if len(all_samples) > target_n:
            # 优先保留重叠的用户（在多个策略中都被选中的）
            overlap_count = defaultdict(int)
            for idx in all_samples:
                if idx in repr_samples:
                    overlap_count[idx] += 1
                if idx in impt_samples:
                    overlap_count[idx] += 1
                if idx in divr_samples:
                    overlap_count[idx] += 1
            
            # 按重叠次数排序
            sorted_samples = sorted(all_samples, key=lambda x: -overlap_count[x])
            all_samples = set(sorted_samples[:target_n])
            print(f"  截断后总数: {len(all_samples)}")
        
        # 如果不足，从剩余用户中随机补充
        elif len(all_samples) < target_n:
            remaining = set(range(self.n_users)) - all_samples
            # 只从有行为的用户中补充
            remaining = {idx for idx in remaining 
                        if self.idx_to_user.get(idx, '') in self.user_behaviors}
            
            n_needed = target_n - len(all_samples)
            if remaining:
                supplement = np.random.choice(
                    list(remaining), 
                    size=min(n_needed, len(remaining)), 
                    replace=False
                )
                all_samples.update(supplement.tolist())
            print(f"  补充后总数: {len(all_samples)}")
        
        # 转换为用户ID
        self.seed_indices = sorted(all_samples)
        self.seed_users = [self.idx_to_user[idx] for idx in self.seed_indices]
        
        print(f"\n✅ 最终种子用户数: {len(self.seed_users)}")
        
        return self.seed_users
    
    def get_seed_embeddings(self) -> np.ndarray:
        """获取种子用户的嵌入矩阵"""
        if not self.seed_indices:
            raise ValueError("请先运行 adaptive_sampling() 进行采样")
        
        return self.user_embeddings[self.seed_indices]
    
    def get_cluster_assignments(self) -> Dict[str, int]:
        """获取用户的聚类归属"""
        if self.cluster_labels is None:
            raise ValueError("请先运行聚类")
        
        assignments = {}
        for user_id, idx in self.user_to_idx.items():
            assignments[user_id] = int(self.cluster_labels[idx])
        
        return assignments
    
    def save_sampling_result(self, output_dir: str) -> None:
        """
        保存采样结果
        
        Args:
            output_dir: 输出目录
        """
        print(f"\n💾 保存采样结果到 {output_dir}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存种子用户列表
        with open(f'{output_dir}/seed_users.json', 'w', encoding='utf-8') as f:
            json.dump({
                'seed_users': self.seed_users,
                'n_seeds': len(self.seed_users),
                'n_total_users': self.n_users,
                'seed_ratio': len(self.seed_users) / self.n_users
            }, f, ensure_ascii=False, indent=2)
        print(f"  ✓ seed_users.json ({len(self.seed_users)} 条)")
        
        # 保存种子用户嵌入
        seed_embeddings = self.get_seed_embeddings()
        np.save(f'{output_dir}/seed_embeddings.npy', seed_embeddings)
        print(f"  ✓ seed_embeddings.npy {seed_embeddings.shape}")
        
        # 保存聚类结果
        if self.cluster_labels is not None:
            cluster_data = {
                'assignments': self.get_cluster_assignments(),
                'n_clusters': len(self.cluster_centers) if self.cluster_centers is not None else 0
            }
            with open(f'{output_dir}/cluster_assignments.json', 'w', encoding='utf-8') as f:
                json.dump(cluster_data, f, ensure_ascii=False)
            print(f"  ✓ cluster_assignments.json")
            
            if self.cluster_centers is not None:
                np.save(f'{output_dir}/cluster_centers.npy', self.cluster_centers)
                print(f"  ✓ cluster_centers.npy {self.cluster_centers.shape}")


def load_sampling_result(data_dir: str) -> Dict:
    """
    加载采样结果
    
    Args:
        data_dir: 数据目录
        
    Returns:
        采样结果字典
    """
    result = {}
    
    # 加载种子用户
    seed_path = f'{data_dir}/seed_users.json'
    with open(seed_path, 'r', encoding='utf-8') as f:
        seed_data = json.load(f)
    result['seed_users'] = seed_data['seed_users']
    result['n_seeds'] = seed_data['n_seeds']
    
    # 加载种子嵌入
    embed_path = f'{data_dir}/seed_embeddings.npy'
    result['seed_embeddings'] = np.load(embed_path)
    
    # 加载聚类结果
    cluster_path = f'{data_dir}/cluster_assignments.json'
    if os.path.exists(cluster_path):
        with open(cluster_path, 'r', encoding='utf-8') as f:
            result['cluster_data'] = json.load(f)
    
    center_path = f'{data_dir}/cluster_centers.npy'
    if os.path.exists(center_path):
        result['cluster_centers'] = np.load(center_path)
    
    return result