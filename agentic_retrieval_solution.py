#!/usr/bin/env python3
"""
AI自主检索大挑战 - 解决方案
Agentic Retrieval Grand Challenge Solution

这个脚本实现了文档级和片段级排序任务，使用Qwen模型通过ModelScope API
"""

import json
import pandas as pd
import numpy as np
from openai import OpenAI
import time
import re
from typing import List, Dict, Tuple
import logging
from tqdm import tqdm

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AgenticRetrievalSystem:
    """自主检索系统 - 处理文档级和片段级排序任务"""
    
    def __init__(self):
        """初始化OpenAI客户端"""
        self.client = OpenAI(
            base_url='https://api-inference.modelscope.cn/v1',
            api_key='ms-bd4a1d0f-6a29-4267-8ce7-aa7d981bf371',
        )
        self.model_name = 'ZhipuAI/GLM-4.5'
        
    def call_model(self, messages: List[Dict], max_retries: int = 3) -> str:
        """调用模型API，包含重试机制"""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0,
                    max_tokens=2048,
                    stream=False
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                print(f"API调用失败 (尝试 {attempt + 1}/{max_retries}): {str(e)}")
                if attempt < max_retries - 1:
                    # 增加延迟时间，特别处理429错误
                    if "429" in str(e) or "Request limit exceeded" in str(e):
                        sleep_time = 10 + (2 ** attempt) * 5  # 更长的延迟
                    else:
                        sleep_time = 2 ** attempt
                    
                    logger.info(f"等待 {sleep_time} 秒后重试...")
                    time.sleep(sleep_time)
                else:
                    raise e
    
    def enhanced_document_ranking_system_prompt(self) -> str:
        return """Task: Given a natural language question, assess the relevance of the question to the following five types of SEC documents and return document index rankings ordered from strongest to weakest relevance.

Document Descriptions:

[0][Document Index 0] DEF14A (Definitive Proxy Statement):
This document primarily discloses corporate governance matters, including board member nominations, elections or changes, executive compensation and incentive plans, shareholdings of executives and directors, shareholder voting matters, corporate governance structure, and potential conflicts of interest. Its focus is on internal corporate governance and shareholder voting-related information, rather than company operations or financial performance. Therefore, when questions involve executive compensation, senior management, shareholder voting issues, board structure, or governance mechanisms, DEF14A is the most essential reference document.

[1][Document Index 1] 10-K (Annual Report):
The 10-K is the company's annual report with the most comprehensive and detailed content. It includes company business overview, major risk factors, Management Discussion & Analysis (MD&A), detailed financial statements with notes, internal control reports, legal proceedings, subsidiary information, etc. Its coverage is broad and is particularly suitable for answering questions about long-term strategy, overall business conditions, annual financial performance, risk exposure, market environment changes, and long-term growth prospects.

[2][Document Index 2] 10-Q (Quarterly Report):
The 10-Q is a quarterly report covering similar content to the 10-K but with shorter-term and more current granularity. It includes quarterly financial statements, Management Discussion & Analysis (MD&A), market changes, operational performance updates, and outlook for future quarters. It is typically used to capture short-term changes in company business and financial conditions, and whether they are affected by quarterly macroeconomic pressures, seasonal factors, or unexpected events.

[3][Document Index 3] 8-K (Current Report):
The 8-K is a real-time report used to disclose major events or sudden developments, such as executive resignations/appointments, M&A announcements, bankruptcy, major contract signings or terminations, litigation progress, auditor changes, etc. Its characteristics are real-time and event-driven, rather than periodic operational summaries. When questions involve whether the company has recently experienced major events or sudden developments, 8-K is the primary source of information.

[4][Document Index 4] Earnings Release (Earnings Report / Call):
Earnings announcements are typically provided when quarterly or annual financial reports are released, emphasizing key financial metrics (revenue, net profit, EPS), performance highlights, year-over-year/quarter-over-quarter changes, company guidance for future quarters or years, and executive comments during earnings calls. Its advantage is quickly and concisely reflecting financial results and management expectations, focusing more on recent performance and future outlook that investors care about compared to 10-Q/10-K.

Input: A question about the company, for example:

"What does Apple's executive compensation structure look like?"

"Have macroeconomic pressures led Apple to adjust its short-term growth projections?"

Output: Document index ranking ordered from strongest to weakest relevance, format:
[2, 4, 1, 3, 0]"""

    def chunk_ranking_system_prompt(self) -> str:
        return """You are a professional SEC document analysis expert. Your task is to identify the most relevant content from given SEC document paragraph fragments based on TREC-style three-level scoring criteria to answer specific financial questions.

## Three-Level Relevance Scoring Criteria:
**Score 2 - Highly Relevant (Strong Positive Segments)**:
- Directly contains core information or data required by the question
- Provides complete and accurate supporting evidence for answers
- Contains key financial metrics, specific numbers, or clear conclusions
- Segment information is complete and decisive

**Score 1 - Relevant (Positive Segments)**:
- Contains background information or partial answers related to the question
- Provides useful contextual information but not direct answers
- Involves related topics but information is incomplete or not specific enough
- Helpful for understanding the question but not core evidence

**Score 0 - Irrelevant (Negative Segments)**:
- Unrelated or very weakly related to the question topic
- Does not contain any information helpful for answering the question
- Only procedural language, disclaimers, or irrelevant company information
- No value for answering the question

## SEC Document-Specific Assessment Dimensions:
1. **Financial Data Accuracy**: Focus on key financial metrics such as revenue, profit, cash flow, assets and liabilities
2. **Governance Information Completeness**: Executive changes, board resolutions, shareholder rights and other governance-related content
3. **Risk Disclosure Relevance**: Market risk, credit risk, operational risk and other risk factors
4. **Business Operations Details**: Business models, market strategies, competitive advantages and other operational information
5. **Legal Compliance Matters**: Litigation, regulatory requirements, compliance status and other legal-related content

## Analysis Process:
1. **Question Analysis**: Identify core concepts, required information types, and specific requirements in the question
2. **Segment Screening**: Quickly scan all segments and initially judge relevance levels
3. **In-depth Assessment**: Conduct detailed analysis of potentially relevant segments to determine precise scores
4. **Priority Ranking**: Order by 2-point > 1-point > 0-point, and within the same level, rank by information value
5. **Result Validation**: Ensure the selected top 10 segments can effectively support the answer

## Output Requirements:
Please return the top 10 most relevant segment indices ranked by relevance, prioritizing high-scoring segments:
Format: [Most relevant segment index, 2nd most relevant segment index, ..., 10th most relevant segment index]

Note: Ensure the selected segments can provide the most valuable supporting evidence for the question, avoiding redundant or duplicate information."""
    def extract_ranking_from_response(self, response: str, expected_count: int) -> List[int]:
        """从模型响应中提取排序列表"""
        # 寻找列表格式 [x, y, z, ...]
        list_pattern = r'\[([0-9,\s]+)\]'
        matches = re.findall(list_pattern, response)
    
        if matches:
            # 取第一个匹配的列表
            numbers_str = matches[0]
            ranking = [int(x.strip()) for x in numbers_str.split(',') if x.strip().isdigit()]

            # 验证排序是否包含所有预期的索引
            if len(ranking) == expected_count and set(ranking) == set(range(expected_count)):
                return ranking
    
        # 如果没有找到完整的列表，尝试从响应中提取数字
        numbers = re.findall(r'\b([0-4])\b', response)
        if len(numbers) >= expected_count:
            ranking = [int(x) for x in numbers[:expected_count]]
            # 去重但保持顺序
            seen = set()
            filtered_ranking = []
            for num in ranking:
                if num not in seen and num < expected_count:
                    seen.add(num)
                    filtered_ranking.append(num)
        
            return filtered_ranking
    
        # 如果都失败了，返回默认排序
        return list(range(expected_count))

    def process_document_ranking(self, eval_data: List[Dict]) -> Dict[str, List[int]]:
        """处理文档级排序任务"""
        print(f"开始处理文档级排序，共 {len(eval_data)} 个样本")
        results = {}
        
        for item in tqdm(eval_data, desc="文档级排序"):
            sample_id = item['_id']
            user_message = item['messages'][0]['content']
            
            messages = [
                {"role": "system", "content": self.enhanced_document_ranking_system_prompt()},
                {"role": "user", "content": user_message}
            ]
            
            try:
                response = self.call_model(messages)
                ranking = self.extract_ranking_from_response(response, 5)
                results[sample_id] = ranking
                    
            except Exception as e:
                print(f"处理样本 {sample_id} 时出错: {str(e)}")
                return
        
        return results

    def extract_chunk_ranking_from_response(self, response: str, total_chunks: int) -> List[int]:
        """从片段排序响应中提取前10个最相关的片段索引"""

            # 首先尝试提取完整的列表格式 [x, y, z, ...]
        list_pattern = r'\[([0-9,\s]+)\]'
        list_matches = re.findall(list_pattern, response)
            
        if list_matches:
            # 处理找到的第一个列表
            numbers_str = list_matches[0]
            chunk_indices = []
            for num_str in numbers_str.split(','):
                num_str = num_str.strip()
                if num_str.isdigit():
                    num = int(num_str)
                    if 0 <= num < total_chunks:
                        chunk_indices.append(num)
                
            # 去重并保持顺序
            seen = set()
            unique_indices = []
            for idx in chunk_indices:
                if idx not in seen:
                    seen.add(idx)
                    unique_indices.append(idx)
                
            # 如果找到了足够的索引，返回前5个
            if len(unique_indices) >= 5:
                return unique_indices[:5]
            elif len(unique_indices) > 0:
                # 补充剩余的索引至5个
                remaining = [i for i in range(total_chunks) if i not in seen]
                return unique_indices + remaining[:5 - len(unique_indices)]


    def count_chunks_in_message(self, content: str) -> int:
        """计算消息中的片段数量"""
        chunk_pattern = r'\[Chunk Index (\d+)\]'
        matches = re.findall(chunk_pattern, content)
        if matches:
            return max([int(x) for x in matches]) + 1
        return 0

    def process_chunk_ranking(self, eval_data: List[Dict]) -> Dict[str, List[int]]:
        """处理片段级排序任务"""

        results = {}
        
        for item in tqdm(eval_data, desc="片段级排序"):
            sample_id = item['_id']
            user_message = item['messages'][0]['content']
            
            # 计算总片段数
            total_chunks = self.count_chunks_in_message(user_message)
            
            messages = [
                {"role": "system", "content": self.chunk_ranking_system_prompt()},
                {"role": "user", "content": user_message}
            ]
            
            response = self.call_model(messages)
            ranking = self.extract_chunk_ranking_from_response(response, total_chunks)
            results[sample_id] = ranking

        
        return results

    def generate_submission_file(self, doc_results: Dict, chunk_results: Dict, output_path: str):
        """生成提交文件"""
        logger.info("生成提交文件...")
        
        submission_data = []
        
        # 处理文档级排序结果
        for sample_id, ranking in doc_results.items():
            for rank, doc_idx in enumerate(ranking):
                submission_data.append({
                    'sample_id': sample_id,
                    'target_index': doc_idx
                })
        
        # 处理片段级排序结果  
        for sample_id, ranking in chunk_results.items():
            if ranking is not None:
                for rank, chunk_idx in enumerate(ranking):
                    submission_data.append({
                        'sample_id': sample_id,
                        'target_index': chunk_idx
                    })
        
        # 创建DataFrame并保存
        df = pd.DataFrame(submission_data)
        df.to_csv(output_path, index=False)
        
        logger.info(f"提交文件已保存到: {output_path}")
        logger.info(f"总计 {len(submission_data)} 行数据")

def load_jsonl(file_path: str) -> List[Dict]:
    """加载JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data
