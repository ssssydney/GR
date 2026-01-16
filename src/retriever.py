#!/usr/bin/env python3
"""
ReLand 检索模块
==============

功能:
1. 基于行为嵌入的相似度检索
2. 为全量用户匹配最相似的种子用户
3. 从Reasoning Pool中检索Rationale

支持的相似度计算方法:
- cosine: 余弦相似度
- euclidean: 欧氏距离
- dot: 点积
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from tqdm import tqdm
import json
import os

from .reasoning_pool import ReasoningPool, PoolEntry


class Retriever:
    """
    Rationale检索器
    
    为全量用户从Reasoning Pool中检索最相似种子用户的Rationale
    """
    
    def __init__(
        self,
        reasoning_pool: ReasoningPool,
        similarity_method: str = "cosine",
        top_k: int = 1
    ):
        """
        初始化检索器
        
        Args:
            reasoning_pool: Reasoning Pool实例
            similarity_method: 相似度计算方法 ("cosine", "euclidean", "dot")
            top_k: 返回最相似的K个结果
        """
        self.pool = reasoning_pool
        self.similarity_method = similarity_method
        self.top_k = top_k
        
        # 预计算归一化的Pool嵌入（用于余弦相似度）
        self._normalized_pool_embeddings: Optional[np.ndarray] = None
        
        if similarity_method == "cosine":
            self._precompute_normalized_embeddings()
    
    def _precompute_normalized_embeddings(self) -> None:
        """预计算归一化的Pool嵌入"""
        embeddings = self.pool.behavior_embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # 避免除零
        norms = np.where(norms > 1e-8, norms, 1.0)
        self._normalized_pool_embeddings = embeddings / norms
    
    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        pool_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        计算查询嵌入与Pool嵌入的相似度
        
        Args:
            query_embedding: 查询嵌入 (embed_dim,) 或 (n_queries, embed_dim)
            pool_embeddings: Pool嵌入矩阵 (n_pool, embed_dim)
            
        Returns:
            相似度分数 (n_pool,) 或 (n_queries, n_pool)
        """
        # 确保是2D
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
            squeeze_output = True
        else:
            squeeze_output = False
        
        if self.similarity_method == "cosine":
            # 归一化查询
            query_norms = np.linalg.norm(query_embedding, axis=1, keepdims=True)
            query_norms = np.where(query_norms > 1e-8, query_norms, 1.0)
            normalized_query = query_embedding / query_norms
            
            # 使用预计算的归一化Pool嵌入
            if self._normalized_pool_embeddings is not None:
                scores = np.dot(normalized_query, self._normalized_pool_embeddings.T)
            else:
                pool_norms = np.linalg.norm(pool_embeddings, axis=1, keepdims=True)
                pool_norms = np.where(pool_norms > 1e-8, pool_norms, 1.0)
                normalized_pool = pool_embeddings / pool_norms
                scores = np.dot(normalized_query, normalized_pool.T)
        
        elif self.similarity_method == "dot":
            scores = np.dot(query_embedding, pool_embeddings.T)
        
        elif self.similarity_method == "euclidean":
            # 欧氏距离转换为相似度（取负）
            diff = query_embedding[:, np.newaxis, :] - pool_embeddings[np.newaxis, :, :]
            distances = np.linalg.norm(diff, axis=2)
            scores = -distances
        
        else:
            raise ValueError(f"不支持的相似度方法: {self.similarity_method}")
        
        if squeeze_output:
            scores = scores.squeeze(0)
        
        return scores
    
    def retrieve_single(
        self,
        user_embedding: np.ndarray
    ) -> List[Tuple[str, float, PoolEntry]]:
        """
        为单个用户检索最相似的种子用户
        
        Args:
            user_embedding: 用户嵌入 (embed_dim,)
            
        Returns:
            [(seed_user_id, similarity_score, PoolEntry), ...] 长度为top_k
        """
        pool_embeddings = self.pool.behavior_embeddings
        scores = self.compute_similarity(user_embedding, pool_embeddings)
        
        # 获取top-k索引
        if self.top_k >= len(scores):
            top_indices = np.argsort(-scores)
        else:
            top_indices = np.argpartition(-scores, self.top_k)[:self.top_k]
            top_indices = top_indices[np.argsort(-scores[top_indices])]
        
        results = []
        for idx in top_indices:
            seed_user_id = self.pool.seed_user_ids[idx]
            score = float(scores[idx])
            entry = self.pool.get_entry(seed_user_id)
            results.append((seed_user_id, score, entry))
        
        return results
    
    def retrieve_batch(
        self,
        user_ids: List[str],
        user_embeddings: np.ndarray,
        user_to_idx: Dict[str, int],
        show_progress: bool = True
    ) -> Dict[str, List[Tuple[str, float, Dict]]]:
        """
        批量检索
        
        Args:
            user_ids: 用户ID列表
            user_embeddings: 用户嵌入矩阵 (n_users, embed_dim)
            user_to_idx: 用户ID到索引的映射
            show_progress: 是否显示进度条
            
        Returns:
            {user_id: [(seed_user_id, score, rationale_dict), ...]}
        """
        print(f"\n🔍 批量检索 (共 {len(user_ids)} 用户, top_k={self.top_k})")
        
        results: Dict[str, List[Tuple[str, float, Dict]]] = {}
        
        # 分批处理以节省内存
        batch_size = 10000
        n_batches = (len(user_ids) + batch_size - 1) // batch_size
        
        pool_embeddings = self.pool.behavior_embeddings
        
        iterator = range(n_batches)
        if show_progress:
            iterator = tqdm(iterator, desc="检索进度")
        
        for batch_idx in iterator:
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(user_ids))
            batch_user_ids = user_ids[start_idx:end_idx]
            
            # 获取批量嵌入
            batch_indices = [user_to_idx[uid] for uid in batch_user_ids]
            batch_embeddings = user_embeddings[batch_indices]
            
            # 计算相似度
            scores = self.compute_similarity(batch_embeddings, pool_embeddings)
            
            # 获取每个用户的top-k
            for i, uid in enumerate(batch_user_ids):
                user_scores = scores[i]
                
                if self.top_k >= len(user_scores):
                    top_indices = np.argsort(-user_scores)
                else:
                    top_indices = np.argpartition(-user_scores, self.top_k)[:self.top_k]
                    top_indices = top_indices[np.argsort(-user_scores[top_indices])]
                
                user_results = []
                for idx in top_indices:
                    seed_user_id = self.pool.seed_user_ids[idx]
                    score = float(user_scores[idx])
                    entry = self.pool.get_entry(seed_user_id)
                    
                    # 转换为字典（不包含嵌入）
                    rationale_dict = {
                        'preference_summary': entry.preference_summary,
                        'recommended_categories': entry.recommended_categories,
                        'product_priority': entry.product_priority
                    }
                    user_results.append((seed_user_id, score, rationale_dict))
                
                results[uid] = user_results
        
        print(f"   ✓ 完成 {len(results)} 用户的检索")
        
        return results
    
    def retrieve_all_users(
        self,
        user_embeddings: np.ndarray,
        user_to_idx: Dict[str, int],
        show_progress: bool = True
    ) -> Dict[str, List[Tuple[str, float, Dict]]]:
        """
        为所有用户检索Rationale
        
        Args:
            user_embeddings: 用户嵌入矩阵
            user_to_idx: 用户ID到索引的映射
            show_progress: 是否显示进度条
            
        Returns:
            检索结果字典
        """
        user_ids = list(user_to_idx.keys())
        return self.retrieve_batch(user_ids, user_embeddings, user_to_idx, show_progress)
    
    def save_retrieval_results(
        self,
        results: Dict[str, List[Tuple[str, float, Dict]]],
        output_path: str
    ) -> None:
        """
        保存检索结果
        
        Args:
            results: 检索结果字典
            output_path: 输出文件路径
        """
        print(f"\n💾 保存检索结果到 {output_path}")
        
        # 转换为可序列化的格式
        serializable_results = {}
        for user_id, matches in results.items():
            serializable_results[user_id] = [
                {
                    'seed_user_id': seed_id,
                    'similarity_score': score,
                    'rationale': rationale
                }
                for seed_id, score, rationale in matches
            ]
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, ensure_ascii=False, indent=2)
        
        print(f"   ✓ 保存 {len(serializable_results)} 条结果")


def load_retrieval_results(filepath: str) -> Dict[str, List[Tuple[str, float, Dict]]]:
    """
    加载检索结果
    
    Args:
        filepath: 文件路径
        
    Returns:
        检索结果字典
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    results = {}
    for user_id, matches in data.items():
        results[user_id] = [
            (m['seed_user_id'], m['similarity_score'], m['rationale'])
            for m in matches
        ]
    
    return results
