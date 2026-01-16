#!/usr/bin/env python3
"""
测试OpenRouter API连接
"""

import requests
import sys

API_KEY = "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"

def test_api():
    print("测试OpenRouter API连接...")
    
    try:
        response = requests.post(
            'https://openrouter.ai/api/v1/chat/completions',
            headers={
                'Authorization': f'Bearer {API_KEY}',
                'Content-Type': 'application/json'
            },
            json={
                'model': 'qwen/qwen3-8b',
                'messages': [{'role': 'user', 'content': '你好，请用一句话回复'}],
                'max_tokens': 50
            },
            timeout=30
        )
        
        print(f'Status: {response.status_code}')
        
        if response.status_code == 200:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            print(f'Response: {content[:200]}')
            print('\n✅ API连接成功!')
            return True
        else:
            print(f'Error: {response.text}')
            return False
            
    except Exception as e:
        print(f'连接失败: {e}')
        return False

if __name__ == "__main__":
    success = test_api()
    sys.exit(0 if success else 1)
