#!/usr/bin/env python3
"""
ReLand LLM推理模块 (多线程优化版)
===============================
"""

import os
import json
import time
import re
import requests
import threading
import itertools
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


@dataclass
class LLMConfig:
    """LLM配置"""
    # 修改：支持单个 key 字符串或 key 列表
    api_key: Union[str, List[str]]
    base_url: str = "https://openrouter.ai/api/v1"
    model: str = "qwen/qwen3-14b"
    max_tokens: int = 500
    temperature: float = 0.7
    timeout: int = 60
    max_retries: int = 3
    retry_delay: float = 2.0


@dataclass
class Rationale:
    """推荐理由数据结构"""
    user_id: str
    raw_response: str
    preference_summary: str
    recommended_categories: List[str]
    category_reasons: str
    product_priority: List[str]
    success: bool
    error_msg: Optional[str] = None


class PromptBuilder:
    """Prompt构建器 (保持不变)"""
    
    DEFAULT_SYSTEM_PROMPT = """你是一位资深的银行客户经理，拥有丰富的金融产品营销经验。
你擅长分析客户的金融需求特征，并根据客户画像和历史行为推荐合适的金融产品。
请基于提供的信息，给出专业、准确的分析和推荐。"""

    DEFAULT_RECOMMENDATION_TEMPLATE = """【客户画像】
{user_profile}

【历史金融行为】
{behavior_text}

【可选产品类别】
- D类(储蓄): 活期存款、定期存款、大额存单、结构性存款等
- C类(信贷): 消费贷、经营贷、信用卡、房贷等
- A类(理财): 稳健型理财、进取型理财、基金、保险等
- N类(渠道): 手机银行、网上银行、微信银行等
- P类(支付): 代扣代缴、快捷支付、收单等

【任务】
请分析该客户的金融需求，并给出推荐建议。请严格按以下格式回答：

Step 1: 用一句话总结该客户的金融需求特征和偏好
Step 2: 推荐2-3个最可能感兴趣的产品类别，并简述理由
Step 3: 给出具体的产品推荐优先级（从高到低，用D/C/A/N/P表示）"""

    DEFAULT_COLD_START_TEMPLATE = """【客户画像】
{user_profile}

【说明】
该客户是新开户客户，暂无金融行为记录。

【任务】
请基于客户画像，推测其可能的金融需求，并推荐合适的入门级产品。请严格按以下格式回答：

Step 1: 基于画像推测客户的生命周期阶段和潜在需求
Step 2: 推荐1-2个最适合新客户的产品类别，并简述理由
Step 3: 给出具体的产品推荐优先级（从高到低，用D/C/A/N/P表示）"""

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        recommendation_template: Optional[str] = None,
        cold_start_template: Optional[str] = None
    ):
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.recommendation_template = recommendation_template or self.DEFAULT_RECOMMENDATION_TEMPLATE
        self.cold_start_template = cold_start_template or self.DEFAULT_COLD_START_TEMPLATE
    
    def build_prompt(self, user_profile: str, behavior_text: str) -> str:
        is_cold_start = (
            not behavior_text or 
            behavior_text == "暂无金融行为记录" or
            behavior_text == "暂无成功办理的金融产品"
        )
        template = self.cold_start_template if is_cold_start else self.recommendation_template
        return template.format(user_profile=user_profile, behavior_text=behavior_text)


class ResponseParser:
    """LLM响应解析器 (保持不变)"""
    
    CATEGORY_KEYWORDS = {
        'D': ['储蓄', '存款', '活期', '定期', '大额存单', '存单', 'D类'],
        'C': ['信贷', '贷款', '消费贷', '经营贷', '信用卡', '房贷', '车贷', 'C类'],
        'A': ['理财', '基金', '投资', '保险', '财富', '资产配置', 'A类'],
        'N': ['渠道', '手机银行', '网银', '微信银行', 'APP', '线上', 'N类'],
        'P': ['支付', '代扣', '代缴', '收单', '快捷支付', '扫码', 'P类']
    }
    
    def parse(self, response: str, user_id: str) -> Rationale:
        preference_summary = self._extract_step(response, 1)
        step2_content = self._extract_step(response, 2)
        recommended_categories = self._extract_categories(step2_content)
        step3_content = self._extract_step(response, 3)
        product_priority = self._extract_priority(step3_content)
        
        if not product_priority and recommended_categories:
            product_priority = recommended_categories
        
        return Rationale(
            user_id=user_id,
            raw_response=response,
            preference_summary=preference_summary,
            recommended_categories=recommended_categories,
            category_reasons=step2_content,
            product_priority=product_priority,
            success=True
        )
    
    def _extract_step(self, response: str, step_num: int) -> str:
        patterns = [
            rf'Step\s*{step_num}\s*[：:]\s*(.*?)(?=Step\s*{step_num+1}|$)',
            rf'步骤\s*{step_num}\s*[：:]\s*(.*?)(?=步骤\s*{step_num+1}|$)',
            rf'{step_num}\s*[\.、]\s*(.*?)(?={step_num+1}\s*[\.、]|$)',
        ]
        for pattern in patterns:
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return ""
    
    def _extract_categories(self, text: str) -> List[str]:
        categories = []
        for cat, keywords in self.CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    if cat not in categories:
                        categories.append(cat)
                    break
        return categories
    
    def _extract_priority(self, text: str) -> List[str]:
        pattern = r'[DCNAP]'
        matches = re.findall(pattern, text.upper())
        seen = set()
        priority = []
        for cat in matches:
            if cat not in seen:
                seen.add(cat)
                priority.append(cat)
        return priority


class LLMReasoner:
    """
    LLM推理器 (多线程优化版)
    """
    
    def __init__(
        self,
        config: LLMConfig,
        prompt_builder: Optional[PromptBuilder] = None,
        response_parser: Optional[ResponseParser] = None
    ):
        self.config = config
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.response_parser = response_parser or ResponseParser()
        
        # 初始化 Key 轮询器
        if isinstance(self.config.api_key, list):
            self._keys = self.config.api_key
        else:
            self._keys = [self.config.api_key]
        
        self._key_cycle = itertools.cycle(self._keys)
        self._key_lock = threading.Lock()
        
        if not self._keys or not self._keys[0]:
            raise ValueError("API Key不能为空")

    def _get_next_key(self) -> str:
        """线程安全地获取下一个Key"""
        with self._key_lock:
            return next(self._key_cycle)
    
    def _call_api(self, prompt: str) -> str:
        """调用LLM API (使用轮询Key)"""
        current_key = self._get_next_key()
        
        headers = {
            "Authorization": f"Bearer {current_key}",
            "Content-Type": "application/json"
        }
        
        url = self.config.base_url
        if not url.endswith('/chat/completions'):
            url = url.rstrip('/') + '/chat/completions'
        
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": self.prompt_builder.system_prompt},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature
        }
        
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.config.timeout
        )
        
        # 处理常见错误
        if response.status_code == 429:
            raise requests.exceptions.RequestException("Rate Limit Exceeded (429)")
        
        response.raise_for_status()
        
        result = response.json()
        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise ValueError(f"API响应格式错误: {result}") from e
    
    def _call_api_with_retry(self, prompt: str) -> str:
        """带重试的API调用"""
        last_error = None
        
        for attempt in range(self.config.max_retries):
            try:
                return self._call_api(prompt)
            except Exception as e:
                last_error = e
                # 遇到429限流时，稍微多等一会
                wait_time = self.config.retry_delay * (attempt + 1)
                if "429" in str(e):
                    wait_time += 2 
                time.sleep(wait_time)
        
        raise last_error

    def generate_rationale(self, user_id: str, user_profile: str, behavior_text: str) -> Rationale:
        """为单个用户生成推荐理由"""
        try:
            prompt = self.prompt_builder.build_prompt(user_profile, behavior_text)
            response = self._call_api_with_retry(prompt)
            rationale = self.response_parser.parse(response, user_id)
            return rationale
        except Exception as e:
            # 返回失败对象，不中断流程
            return Rationale(
                user_id=user_id,
                raw_response="",
                preference_summary="",
                recommended_categories=[],
                category_reasons="",
                product_priority=[],
                success=False,
                error_msg=str(e)
            )

    def batch_generate(
        self,
        seed_users: List[str],
        user_profiles: Dict[str, str],
        user_behavior_texts: Dict[str, str],
        batch_size: int = 10, # 在多线程模式下，此参数主要用于保存频率
        max_workers: int = 10, # 新增：线程数
        save_interval: int = 100,
        output_path: Optional[str] = None,
        show_progress: bool = True
    ) -> Dict[str, Rationale]:
        """
        批量生成推荐理由 (多线程并发)
        """
        print(f"\n🤖 开始批量LLM推理 (共 {len(seed_users)} 用户)")
        print(f"   模型: {self.config.model}")
        print(f"   并发线程数: {max_workers}")
        print(f"   可用Key数量: {len(self._keys)}")
        
        results: Dict[str, Rationale] = {}
        # 线程锁用于保护 results 字典的写入 (虽然 CPython 的 dict 操作是原子性的，但加锁更保险)
        results_lock = threading.Lock()
        
        # 准备任务数据
        tasks = []
        for user_id in seed_users:
            profile = user_profiles.get(user_id, "")
            behavior = user_behavior_texts.get(user_id, "暂无金融行为记录")
            if profile:
                tasks.append((user_id, profile, behavior))
        
        # 使用 ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_user = {
                executor.submit(self.generate_rationale, uid, prof, beh): uid 
                for uid, prof, beh in tasks
            }
            
            # 使用 tqdm 显示进度
            iterator = as_completed(future_to_user)
            if show_progress:
                iterator = tqdm(iterator, total=len(tasks), desc="多线程推理中")
            
            completed_count = 0
            
            for future in iterator:
                user_id = future_to_user[future]
                try:
                    rationale = future.result()
                    with results_lock:
                        results[user_id] = rationale
                except Exception as e:
                    print(f"   Critical Error for {user_id}: {e}")
                
                completed_count += 1
                
                # 定期保存
                if output_path and completed_count % save_interval == 0:
                    with results_lock:
                        self._save_intermediate(results, output_path)
        
        # 最终保存
        if output_path:
            self._save_intermediate(results, output_path)
        
        # 统计
        success_count = sum(1 for r in results.values() if r.success)
        print(f"\n✅ LLM推理完成")
        print(f"   成功: {success_count}/{len(seed_users)}")
        
        return results
    
    def _save_intermediate(self, results: Dict[str, Rationale], output_path: str) -> None:
        """保存中间结果"""
        data = {}
        for user_id, rationale in results.items():
            data[user_id] = {
                'raw_response': rationale.raw_response,
                'preference_summary': rationale.preference_summary,
                'recommended_categories': rationale.recommended_categories,
                'category_reasons': rationale.category_reasons,
                'product_priority': rationale.product_priority,
                'success': rationale.success,
                'error_msg': rationale.error_msg
            }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


def load_rationales(filepath: str) -> Dict[str, Rationale]:
    """加载保存的Rationale (保持不变)"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    results = {}
    for user_id, item in data.items():
        results[user_id] = Rationale(
            user_id=user_id,
            raw_response=item['raw_response'],
            preference_summary=item['preference_summary'],
            recommended_categories=item['recommended_categories'],
            category_reasons=item['category_reasons'],
            product_priority=item['product_priority'],
            success=item['success'],
            error_msg=item.get('error_msg')
        )
    return results