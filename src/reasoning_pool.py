#!/usr/bin/env python3
"""
ReLand Reasoning Pool 管理模块
=============================

功能:
1. 构建Reasoning Pool (种子用户嵌入 + Rationale)
2. Rationale文本编码
3. Pool的保存和加载
4. Pool统计和质量分析
"""

import numpy as np
import json
import os
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import hashlib


@dataclass
class PoolEntry:
    """Reasoning Pool条目"""
    user_id: str
    embedding: np.ndarray  # 用户行为嵌入
    rationale_embedding: np.ndarray  # Rationale文本嵌入
    preference_summary: str
    recommended_categories: List[str]
    product_priority: List[str]
    raw_rationale: str


class TextEncoder:
    """
    文本编码器
    
    将Rationale文本编码为向量
    支持多种编码方式
    """
    
    def __init__(self, method: str = "hash", embed_dim: int = 256):
        """
        初始化编码器
        
        Args:
            method: 编码方法 ("hash", "tfidf", "sentence_transformer")
            embed_dim: 嵌入维度
        """
        self.method = method
        self.embed_dim = embed_dim
        self._encoder = None
        
        if method == "sentence_transformer":
            self._init_sentence_transformer()
    
    def _init_sentence_transformer(self) -> None:
        """初始化SentenceTransformer"""
        try:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            self.embed_dim = 384  # 该模型的输出维度
        except ImportError:
            raise ImportError(
                "使用sentence_transformer方法需要安装sentence-transformers: "
                "pip install sentence-transformers"
            )
    
    def encode(self, text: str) -> np.ndarray:
        """
        编码单个文本
        
        Args:
            text: 输入文本
            
        Returns:
            嵌入向量
        """
        if self.method == "hash":
            return self._hash_encode(text)
        elif self.method == "sentence_transformer":
            return self._transformer_encode(text)
        else:
            raise ValueError(f"不支持的编码方法: {self.method}")
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        批量编码文本
        
        Args:
            texts: 文本列表
            
        Returns:
            嵌入矩阵 (n_texts, embed_dim)
        """
        if self.method == "sentence_transformer" and self._encoder is not None:
            return self._encoder.encode(texts, show_progress_bar=True)
        else:
            embeddings = [self.encode(text) for text in texts]
            return np.array(embeddings)
    
    def _hash_encode(self, text: str) -> np.ndarray:
        """基于哈希的文本编码"""
        embedding = np.zeros(self.embed_dim, dtype=np.float32)
        
        if not text:
            return embedding
        
        # 分词（简单按字符和标点分割）
        tokens = []
        current_token = ""
        for char in text:
            if char.isalnum() or '\u4e00' <= char <= '\u9fff':
                current_token += char
            else:
                if current_token:
                    tokens.append(current_token)
                    current_token = ""
        if current_token:
            tokens.append(current_token)
        
        # 哈希编码
        for i, token in enumerate(tokens):
            # 使用MD5哈希
            hash_val = int(hashlib.md5(token.encode()).hexdigest(), 16)
            
            # 映射到嵌入维度
            idx = hash_val % self.embed_dim
            
            # 根据位置加权
            weight = 1.0 / (1 + i * 0.1)
            
            # 确定符号
            sign = 1 if (hash_val // self.embed_dim) % 2 == 0 else -1
            
            embedding[idx] += sign * weight
        
        # 归一化
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def _transformer_encode(self, text: str) -> np.ndarray:
        """使用SentenceTransformer编码"""
        if self._encoder is None:
            raise RuntimeError("SentenceTransformer未初始化")
        
        return self._encoder.encode(text)


class ReasoningPool:
    """
    LLM Reasoning Pool
    
    存储种子用户的嵌入和对应的Rationale
    支持高效的相似度检索
    """
    
    def __init__(
        self,
        text_encoder: Optional[TextEncoder] = None,
        rationale_embed_dim: int = 256
    ):
        """
        初始化Reasoning Pool
        
        Args:
            text_encoder: 文本编码器
            rationale_embed_dim: Rationale嵌入维度
        """
        self.text_encoder = text_encoder or TextEncoder(method="hash", embed_dim=rationale_embed_dim)
        self.rationale_embed_dim = rationale_embed_dim
        
        # Pool数据
        self.entries: Dict[str, PoolEntry] = {}
        self.seed_user_ids: List[str] = []
        
        # 矩阵形式（用于快速检索）
        self._behavior_embeddings: Optional[np.ndarray] = None
        self._rationale_embeddings: Optional[np.ndarray] = None
        self._is_built = False
    
    def add_entry(
        self,
        user_id: str,
        behavior_embedding: np.ndarray,
        preference_summary: str,
        recommended_categories: List[str],
        product_priority: List[str],
        raw_rationale: str
    ) -> None:
        """
        添加一个条目到Pool
        
        Args:
            user_id: 用户ID
            behavior_embedding: 用户行为嵌入
            preference_summary: 偏好总结
            recommended_categories: 推荐类别
            product_priority: 产品优先级
            raw_rationale: 原始Rationale文本
        """
        # 编码Rationale
        rationale_text = f"{preference_summary} {' '.join(recommended_categories)} {' '.join(product_priority)}"
        rationale_embedding = self.text_encoder.encode(rationale_text)
        
        entry = PoolEntry(
            user_id=user_id,
            embedding=behavior_embedding,
            rationale_embedding=rationale_embedding,
            preference_summary=preference_summary,
            recommended_categories=recommended_categories,
            product_priority=product_priority,
            raw_rationale=raw_rationale
        )
        
        self.entries[user_id] = entry
        self._is_built = False  # 需要重新构建矩阵
    
    def build_from_results(
        self,
        seed_users: List[str],
        seed_embeddings: np.ndarray,
        rationales: Dict[str, Any]
    ) -> None:
        """
        从采样和LLM推理结果构建Pool
        
        Args:
            seed_users: 种子用户ID列表
            seed_embeddings: 种子用户嵌入矩阵 (n_seeds, embed_dim)
            rationales: LLM生成的Rationale字典 {user_id: Rationale}
        """
        print(f"\n🔷 构建Reasoning Pool...")
        print(f"   种子用户数: {len(seed_users)}")
        
        if len(seed_users) != seed_embeddings.shape[0]:
            raise ValueError(
                f"种子用户数量({len(seed_users)})与嵌入矩阵行数({seed_embeddings.shape[0]})不匹配"
            )
        
        success_count = 0
        
        for i, user_id in enumerate(seed_users):
            if user_id not in rationales:
                continue
            
            rationale = rationales[user_id]
            
            # 跳过失败的Rationale
            if hasattr(rationale, 'success') and not rationale.success:
                continue
            
            # 获取Rationale属性
            if hasattr(rationale, 'preference_summary'):
                preference_summary = rationale.preference_summary
                recommended_categories = rationale.recommended_categories
                product_priority = rationale.product_priority
                raw_rationale = rationale.raw_response
            else:
                # 字典形式
                preference_summary = rationale.get('preference_summary', '')
                recommended_categories = rationale.get('recommended_categories', [])
                product_priority = rationale.get('product_priority', [])
                raw_rationale = rationale.get('raw_response', '')
            
            self.add_entry(
                user_id=user_id,
                behavior_embedding=seed_embeddings[i],
                preference_summary=preference_summary,
                recommended_categories=recommended_categories,
                product_priority=product_priority,
                raw_rationale=raw_rationale
            )
            
            success_count += 1
        
        self.seed_user_ids = list(self.entries.keys())
        print(f"   成功添加: {success_count} 条")
        
        # 构建矩阵
        self._build_matrices()
    
    def _build_matrices(self) -> None:
        """构建嵌入矩阵用于快速检索"""
        if not self.entries:
            raise ValueError("Pool为空，无法构建矩阵")
        
        n_entries = len(self.entries)
        behavior_dim = list(self.entries.values())[0].embedding.shape[0]
        rationale_dim = list(self.entries.values())[0].rationale_embedding.shape[0]
        
        self._behavior_embeddings = np.zeros((n_entries, behavior_dim), dtype=np.float32)
        self._rationale_embeddings = np.zeros((n_entries, rationale_dim), dtype=np.float32)
        
        for i, user_id in enumerate(self.seed_user_ids):
            entry = self.entries[user_id]
            self._behavior_embeddings[i] = entry.embedding
            self._rationale_embeddings[i] = entry.rationale_embedding
        
        self._is_built = True
        print(f"   行为嵌入矩阵: {self._behavior_embeddings.shape}")
        print(f"   Rationale嵌入矩阵: {self._rationale_embeddings.shape}")
    
    @property
    def behavior_embeddings(self) -> np.ndarray:
        """获取行为嵌入矩阵"""
        if not self._is_built:
            self._build_matrices()
        return self._behavior_embeddings
    
    @property
    def rationale_embeddings(self) -> np.ndarray:
        """获取Rationale嵌入矩阵"""
        if not self._is_built:
            self._build_matrices()
        return self._rationale_embeddings
    
    def get_entry(self, user_id: str) -> PoolEntry:
        """获取指定用户的Pool条目"""
        if user_id not in self.entries:
            raise KeyError(f"用户 {user_id} 不在Reasoning Pool中")
        return self.entries[user_id]
    
    def get_entry_by_index(self, index: int) -> PoolEntry:
        """按索引获取Pool条目"""
        if index < 0 or index >= len(self.seed_user_ids):
            raise IndexError(f"索引 {index} 超出范围 [0, {len(self.seed_user_ids)})")
        user_id = self.seed_user_ids[index]
        return self.entries[user_id]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取Pool统计信息"""
        stats = {
            'n_entries': len(self.entries),
            'behavior_embed_dim': self._behavior_embeddings.shape[1] if self._is_built else 0,
            'rationale_embed_dim': self._rationale_embeddings.shape[1] if self._is_built else 0
        }
        
        # 类别分布
        category_counts = defaultdict(int)
        for entry in self.entries.values():
            for cat in entry.recommended_categories:
                category_counts[cat] += 1
        stats['category_distribution'] = dict(category_counts)
        
        # 优先级分布
        priority_first = defaultdict(int)
        for entry in self.entries.values():
            if entry.product_priority:
                priority_first[entry.product_priority[0]] += 1
        stats['priority_first_distribution'] = dict(priority_first)
        
        return stats
    
    def save(self, output_dir: str) -> None:
        """
        保存Reasoning Pool
        
        Args:
            output_dir: 输出目录
        """
        print(f"\n💾 保存Reasoning Pool到 {output_dir}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存元数据和Rationale
        metadata = {
            'seed_user_ids': self.seed_user_ids,
            'n_entries': len(self.entries),
            'rationale_embed_dim': self.rationale_embed_dim,
            'text_encoder_method': self.text_encoder.method
        }
        
        entries_data = {}
        for user_id, entry in self.entries.items():
            entries_data[user_id] = {
                'preference_summary': entry.preference_summary,
                'recommended_categories': entry.recommended_categories,
                'product_priority': entry.product_priority,
                'raw_rationale': entry.raw_rationale
            }
        
        with open(f'{output_dir}/pool_metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        print(f"   ✓ pool_metadata.json")
        
        with open(f'{output_dir}/pool_entries.json', 'w', encoding='utf-8') as f:
            json.dump(entries_data, f, ensure_ascii=False, indent=2)
        print(f"   ✓ pool_entries.json ({len(entries_data)} 条)")
        
        # 保存嵌入矩阵
        if self._is_built:
            np.save(f'{output_dir}/pool_behavior_embeddings.npy', self._behavior_embeddings)
            print(f"   ✓ pool_behavior_embeddings.npy {self._behavior_embeddings.shape}")
            
            np.save(f'{output_dir}/pool_rationale_embeddings.npy', self._rationale_embeddings)
            print(f"   ✓ pool_rationale_embeddings.npy {self._rationale_embeddings.shape}")
        
        # 保存统计信息
        stats = self.get_statistics()
        with open(f'{output_dir}/pool_statistics.json', 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"   ✓ pool_statistics.json")
    
    @classmethod
    def load(cls, input_dir: str) -> 'ReasoningPool':
        """
        加载Reasoning Pool
        
        Args:
            input_dir: 输入目录
            
        Returns:
            ReasoningPool实例
        """
        print(f"\n📂 加载Reasoning Pool从 {input_dir}")
        
        # 加载元数据
        with open(f'{input_dir}/pool_metadata.json', 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # 创建实例
        pool = cls(
            text_encoder=TextEncoder(
                method=metadata.get('text_encoder_method', 'hash'),
                embed_dim=metadata.get('rationale_embed_dim', 256)
            ),
            rationale_embed_dim=metadata.get('rationale_embed_dim', 256)
        )
        
        # 加载条目
        with open(f'{input_dir}/pool_entries.json', 'r', encoding='utf-8') as f:
            entries_data = json.load(f)
        
        # 加载嵌入矩阵
        behavior_embeddings = np.load(f'{input_dir}/pool_behavior_embeddings.npy')
        rationale_embeddings = np.load(f'{input_dir}/pool_rationale_embeddings.npy')
        
        # 重建条目
        seed_user_ids = metadata['seed_user_ids']
        for i, user_id in enumerate(seed_user_ids):
            if user_id not in entries_data:
                continue
            
            entry_data = entries_data[user_id]
            entry = PoolEntry(
                user_id=user_id,
                embedding=behavior_embeddings[i],
                rationale_embedding=rationale_embeddings[i],
                preference_summary=entry_data['preference_summary'],
                recommended_categories=entry_data['recommended_categories'],
                product_priority=entry_data['product_priority'],
                raw_rationale=entry_data['raw_rationale']
            )
            pool.entries[user_id] = entry
        
        pool.seed_user_ids = list(pool.entries.keys())
        pool._behavior_embeddings = behavior_embeddings
        pool._rationale_embeddings = rationale_embeddings
        pool._is_built = True
        
        print(f"   ✓ 加载 {len(pool.entries)} 条")
        
        return pool