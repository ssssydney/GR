#!/usr/bin/env python3
"""
ReLand 金融产品推荐系统
======================

基于检索增强的大语言模型金融产品推荐框架

模块说明:
- data_processor: 数据预处理与特征工程
- seed_sampler: 种子用户采样
- llm_reasoner: LLM推理生成Rationale
- reasoning_pool: Reasoning Pool管理
- retriever: 相似度检索
- recommender: 推荐生成

使用示例:
---------
>>> from src import ReLandDataProcessor, SeedUserSampler, ReasoningPool
>>> from src import Retriever, ReLandRecommender
>>> 
>>> # 1. 数据处理
>>> processor = ReLandDataProcessor(cust_file, event_file, product_file)
>>> data = processor.run_pipeline()
>>> 
>>> # 2. 种子用户采样
>>> sampler = SeedUserSampler(embeddings, user_to_idx, behaviors)
>>> seed_users = sampler.adaptive_sampling(target_n=1000)
>>> 
>>> # 3. LLM推理（需要API Key）
>>> from src import LLMReasoner, LLMConfig
>>> config = LLMConfig(api_key="your-key")
>>> reasoner = LLMReasoner(config)
>>> rationales = reasoner.batch_generate(seed_users, profiles, behavior_texts)
>>> 
>>> # 4. 构建Reasoning Pool
>>> pool = ReasoningPool()
>>> pool.build_from_results(seed_users, seed_embeddings, rationales)
>>> 
>>> # 5. 检索
>>> retriever = Retriever(pool, similarity_method="cosine")
>>> results = retriever.retrieve_all_users(embeddings, user_to_idx)
>>> 
>>> # 6. 生成推荐
>>> recommender = ReLandRecommender(product_matcher, behaviors)
>>> recommendations = recommender.batch_recommend(results)
"""

__version__ = "0.1.0"
__author__ = "ReLand Team"

# 数据处理模块
from .data_processor import (
    ReLandDataProcessor,
    load_processed_data,
)

# 种子用户采样模块
from .seed_sampler import (
    SeedUserSampler,
    load_sampling_result,
)

# LLM推理模块
from .llm_reasoner import (
    LLMConfig,
    LLMReasoner,
    PromptBuilder,
    ResponseParser,
    Rationale,
    load_rationales,
)

# Reasoning Pool模块
from .reasoning_pool import (
    ReasoningPool,
    TextEncoder,
    PoolEntry,
)

# 检索模块
from .retriever import (
    Retriever,
    load_retrieval_results,
)

# 推荐模块
from .recommender import (
    ReLandRecommender,
    ProductMatcher,
    ColdStartRecommender,
    Recommendation,
    load_recommendations,
)

# 导出所有公开接口
__all__ = [
    # 版本信息
    "__version__",
    "__author__",
    
    # 数据处理
    "ReLandDataProcessor",
    "load_processed_data",
    
    # 采样
    "SeedUserSampler",
    "load_sampling_result",
    
    # LLM推理
    "LLMConfig",
    "LLMReasoner",
    "PromptBuilder",
    "ResponseParser",
    "Rationale",
    "load_rationales",
    
    # Reasoning Pool
    "ReasoningPool",
    "TextEncoder",
    "PoolEntry",
    
    # 检索
    "Retriever",
    "load_retrieval_results",
    
    # 推荐
    "ReLandRecommender",
    "ProductMatcher",
    "ColdStartRecommender",
    "Recommendation",
    "load_recommendations",
]


def get_version() -> str:
    """获取版本号"""
    return __version__


def print_info() -> None:
    """打印系统信息"""
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                    ReLand 金融推荐系统                        ║
║                      版本: {__version__}                            ║
╠══════════════════════════════════════════════════════════════╣
║  基于检索增强的大语言模型金融产品推荐框架                    ║
║                                                              ║
║  模块:                                                       ║
║    • data_processor  - 数据预处理                           ║
║    • seed_sampler    - 种子用户采样                         ║
║    • llm_reasoner    - LLM推理                              ║
║    • reasoning_pool  - Reasoning Pool                       ║
║    • retriever       - 相似度检索                           ║
║    • recommender     - 推荐生成                             ║
╚══════════════════════════════════════════════════════════════╝
""")