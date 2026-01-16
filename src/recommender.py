#!/usr/bin/env python3
"""
ReLand 推荐生成模块
==================

功能:
1. 基于检索到的Rationale生成最终推荐
2. 融合用户自身特征和Rationale
3. 产品推荐排序和多样性控制
4. 新产品冷启动推荐
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Set
from collections import defaultdict
from dataclasses import dataclass
import json
import os


@dataclass
class Recommendation:
    """推荐结果"""
    user_id: str
    recommended_products: List[str]  # 推荐产品ID列表
    recommended_categories: List[str]  # 推荐类别列表
    rationale_source: str  # Rationale来源（种子用户ID）
    similarity_score: float  # 与种子用户的相似度
    preference_summary: str  # 偏好总结
    confidence: float  # 推荐置信度


class ProductMatcher:
    """
    产品匹配器
    
    将类别推荐映射到具体产品
    """
    
    def __init__(
        self,
        product_info: Dict[str, Dict],
        category_products: Optional[Dict[str, List[str]]] = None
    ):
        """
        初始化产品匹配器
        
        Args:
            product_info: 产品信息字典 {prod_id: {name, category, ...}}
            category_products: 类别到产品的映射 {category: [prod_id, ...]}
        """
        self.product_info = product_info
        
        # 构建类别到产品的映射
        if category_products is not None:
            self.category_products = category_products
        else:
            self.category_products = self._build_category_products()
    
    def _build_category_products(self) -> Dict[str, List[str]]:
        """从产品信息构建类别映射"""
        mapping = defaultdict(list)
        
        for prod_id, info in self.product_info.items():
            category = info.get('category', '')
            if not category and len(prod_id) > 0:
                category = prod_id[0]  # 从产品ID首字母推断
            
            if category:
                mapping[category].append(prod_id)
        
        return dict(mapping)
    
    def get_products_by_category(
        self,
        category: str,
        limit: int = 5,
        exclude: Optional[Set[str]] = None
    ) -> List[str]:
        """
        获取指定类别的产品
        
        Args:
            category: 产品类别 (D/C/A/N/P)
            limit: 最大返回数量
            exclude: 要排除的产品ID集合
            
        Returns:
            产品ID列表
        """
        products = self.category_products.get(category, [])
        
        if exclude:
            products = [p for p in products if p not in exclude]
        
        # 优先返回新产品
        new_products = [p for p in products 
                       if self.product_info.get(p, {}).get('new_flag', 0) == 1]
        old_products = [p for p in products 
                       if self.product_info.get(p, {}).get('new_flag', 0) != 1]
        
        sorted_products = new_products + old_products
        
        return sorted_products[:limit]
    
    def match_products(
        self,
        category_priority: List[str],
        total_limit: int = 5,
        per_category_limit: int = 3,
        exclude: Optional[Set[str]] = None
    ) -> List[str]:
        """
        根据类别优先级匹配产品
        
        Args:
            category_priority: 类别优先级列表 ["D", "C", "A", ...]
            total_limit: 总推荐数量限制
            per_category_limit: 每类别数量限制
            exclude: 要排除的产品ID
            
        Returns:
            产品ID列表（按优先级排序）
        """
        result = []
        exclude = exclude or set()
        
        for category in category_priority:
            products = self.get_products_by_category(
                category,
                limit=per_category_limit,
                exclude=exclude | set(result)
            )
            result.extend(products)
            
            if len(result) >= total_limit:
                break
        
        return result[:total_limit]


class ReLandRecommender:
    """
    ReLand推荐器
    
    基于检索到的Rationale生成个性化推荐
    """
    
    def __init__(
        self,
        product_matcher: ProductMatcher,
        user_behaviors: Dict[str, List[Dict]],
        top_n: int = 5,
        category_diversity: bool = True
    ):
        """
        初始化推荐器
        
        Args:
            product_matcher: 产品匹配器
            user_behaviors: 用户行为记录
            top_n: 推荐产品数量
            category_diversity: 是否保证类别多样性
        """
        self.product_matcher = product_matcher
        self.user_behaviors = user_behaviors
        self.top_n = top_n
        self.category_diversity = category_diversity
    
    def _get_user_owned_products(self, user_id: str) -> Set[str]:
        """获取用户已持有的产品"""
        behaviors = self.user_behaviors.get(user_id, [])
        owned = set()
        
        for b in behaviors:
            if b.get('is_success', False):
                prod_id = b.get('prod_id', '')
                if prod_id:
                    owned.add(prod_id)
        
        return owned
    
    def generate_recommendation(
        self,
        user_id: str,
        retrieval_result: List[Tuple[str, float, Dict]]
    ) -> Recommendation:
        """
        为单个用户生成推荐
        
        Args:
            user_id: 用户ID
            retrieval_result: 检索结果 [(seed_user_id, score, rationale), ...]
            
        Returns:
            Recommendation对象
        """
        if not retrieval_result:
            raise ValueError(f"用户 {user_id} 没有检索到任何Rationale")
        
        # 使用最相似的种子用户的Rationale
        seed_user_id, similarity_score, rationale = retrieval_result[0]
        
        # 获取推荐类别优先级
        category_priority = rationale.get('product_priority', [])
        recommended_categories = rationale.get('recommended_categories', [])
        preference_summary = rationale.get('preference_summary', '')
        
        # 如果没有优先级，使用推荐类别
        if not category_priority and recommended_categories:
            category_priority = recommended_categories
        
        # 默认优先级
        if not category_priority:
            category_priority = ['D', 'A', 'C', 'N', 'P']
        
        # 获取用户已持有的产品
        owned_products = self._get_user_owned_products(user_id)
        
        # 匹配具体产品
        if self.category_diversity:
            # 保证每个推荐类别至少有一个产品
            recommended_products = self.product_matcher.match_products(
                category_priority=category_priority,
                total_limit=self.top_n,
                per_category_limit=max(1, self.top_n // len(category_priority)) if category_priority else 2,
                exclude=owned_products
            )
        else:
            recommended_products = self.product_matcher.match_products(
                category_priority=category_priority,
                total_limit=self.top_n,
                per_category_limit=self.top_n,
                exclude=owned_products
            )
        
        # 计算置信度
        confidence = self._compute_confidence(similarity_score, len(retrieval_result))
        
        return Recommendation(
            user_id=user_id,
            recommended_products=recommended_products,
            recommended_categories=category_priority[:3],
            rationale_source=seed_user_id,
            similarity_score=similarity_score,
            preference_summary=preference_summary,
            confidence=confidence
        )
    
    def _compute_confidence(self, similarity_score: float, n_matches: int) -> float:
        """计算推荐置信度"""
        # 基于相似度和匹配数量计算
        base_confidence = (similarity_score + 1) / 2  # 归一化到[0,1]
        match_bonus = min(n_matches / 5, 0.2)  # 多个匹配提供额外置信
        
        return min(base_confidence + match_bonus, 1.0)
    
    def batch_recommend(
        self,
        retrieval_results: Dict[str, List[Tuple[str, float, Dict]]],
        show_progress: bool = True
    ) -> Dict[str, Recommendation]:
        """
        批量生成推荐
        
        Args:
            retrieval_results: 检索结果字典
            show_progress: 是否显示进度
            
        Returns:
            {user_id: Recommendation}
        """
        print(f"\n🎯 批量生成推荐 (共 {len(retrieval_results)} 用户)")
        
        recommendations = {}
        
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(retrieval_results.items(), desc="生成推荐")
        else:
            iterator = retrieval_results.items()
        
        for user_id, retrieval_result in iterator:
            rec = self.generate_recommendation(user_id, retrieval_result)
            recommendations[user_id] = rec
        
        # 统计
        total_products = sum(len(r.recommended_products) for r in recommendations.values())
        avg_products = total_products / len(recommendations) if recommendations else 0
        avg_confidence = np.mean([r.confidence for r in recommendations.values()]) if recommendations else 0
        
        print(f"   ✓ 完成 {len(recommendations)} 用户的推荐")
        print(f"   平均推荐产品数: {avg_products:.2f}")
        print(f"   平均置信度: {avg_confidence:.3f}")
        
        return recommendations
    
    def save_recommendations(
        self,
        recommendations: Dict[str, Recommendation],
        output_path: str
    ) -> None:
        """
        保存推荐结果
        
        Args:
            recommendations: 推荐结果字典
            output_path: 输出文件路径
        """
        print(f"\n💾 保存推荐结果到 {output_path}")
        
        data = {}
        for user_id, rec in recommendations.items():
            data[user_id] = {
                'recommended_products': rec.recommended_products,
                'recommended_categories': rec.recommended_categories,
                'rationale_source': rec.rationale_source,
                'similarity_score': rec.similarity_score,
                'preference_summary': rec.preference_summary,
                'confidence': rec.confidence
            }
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"   ✓ 保存 {len(data)} 条推荐")


class ColdStartRecommender:
    """
    冷启动推荐器
    
    针对新产品和新用户的推荐
    """
    
    def __init__(
        self,
        product_info: Dict[str, Dict],
        user_profiles: Dict[str, str]
    ):
        """
        初始化冷启动推荐器
        
        Args:
            product_info: 产品信息字典
            user_profiles: 用户画像字典
        """
        self.product_info = product_info
        self.user_profiles = user_profiles
        
        # 识别新产品
        self.new_products = {
            pid for pid, info in product_info.items()
            if info.get('new_flag', 0) == 1
        }
    
    def recommend_for_new_product(
        self,
        product_id: str,
        user_ids: List[str],
        top_n: int = 100
    ) -> List[Tuple[str, float]]:
        """
        为新产品推荐目标客户
        
        Args:
            product_id: 新产品ID
            user_ids: 候选用户ID列表
            top_n: 返回数量
            
        Returns:
            [(user_id, score), ...] 排序后的用户列表
        """
        if product_id not in self.product_info:
            raise ValueError(f"产品 {product_id} 不存在")
        
        product = self.product_info[product_id]
        target_group = product.get('target_group', '')
        category = product.get('category', product_id[0] if product_id else '')
        
        scores = []
        
        for user_id in user_ids:
            profile = self.user_profiles.get(user_id, '')
            score = self._compute_match_score(profile, target_group, category)
            scores.append((user_id, score))
        
        # 按分数排序
        scores.sort(key=lambda x: -x[1])
        
        return scores[:top_n]
    
    def _compute_match_score(
        self,
        user_profile: str,
        target_group: str,
        category: str
    ) -> float:
        """计算用户与产品的匹配分数"""
        score = 0.0
        
        # 基于关键词匹配
        if target_group and user_profile:
            # 简单的关键词匹配
            keywords = target_group.split()
            for keyword in keywords:
                if keyword in user_profile:
                    score += 0.2
        
        # 基于类别的启发式规则
        if category == 'C':  # 信贷类
            if '25' <= user_profile[:2] <= '45':  # 25-45岁
                score += 0.3
        elif category == 'A':  # 理财类
            if '本科' in user_profile or '硕士' in user_profile:
                score += 0.2
        elif category == 'D':  # 储蓄类
            if '45' <= user_profile[:2] <= '65':  # 中老年
                score += 0.2
        
        return min(score, 1.0)
    
    def recommend_for_new_user(
        self,
        user_id: str,
        available_products: List[str],
        top_n: int = 5
    ) -> List[Tuple[str, float]]:
        """
        为新用户推荐产品
        
        Args:
            user_id: 用户ID
            available_products: 可推荐的产品列表
            top_n: 返回数量
            
        Returns:
            [(product_id, score), ...]
        """
        if user_id not in self.user_profiles:
            raise ValueError(f"用户 {user_id} 的画像不存在")
        
        profile = self.user_profiles[user_id]
        scores = []
        
        for prod_id in available_products:
            if prod_id not in self.product_info:
                continue
            
            product = self.product_info[prod_id]
            target_group = product.get('target_group', '')
            category = product.get('category', prod_id[0] if prod_id else '')
            
            score = self._compute_match_score(profile, target_group, category)
            
            # 新产品加分
            if prod_id in self.new_products:
                score += 0.1
            
            scores.append((prod_id, score))
        
        scores.sort(key=lambda x: -x[1])
        
        return scores[:top_n]


def load_recommendations(filepath: str) -> Dict[str, Recommendation]:
    """
    加载推荐结果
    
    Args:
        filepath: 文件路径
        
    Returns:
        推荐结果字典
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    recommendations = {}
    for user_id, rec_data in data.items():
        recommendations[user_id] = Recommendation(
            user_id=user_id,
            recommended_products=rec_data['recommended_products'],
            recommended_categories=rec_data['recommended_categories'],
            rationale_source=rec_data['rationale_source'],
            similarity_score=rec_data['similarity_score'],
            preference_summary=rec_data['preference_summary'],
            confidence=rec_data['confidence']
        )
    
    return recommendations