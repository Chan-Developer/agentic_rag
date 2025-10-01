#!/usr/bin/env python3
"""
批量处理脚本 - 用于处理大规模数据集
专门针对chunk级别数据的高效处理
"""

import json
import pandas as pd
import os
from agentic_retrieval_solution import AgenticRetrievalSystem, load_jsonl
import logging
from typing import Dict, List, Generator
import time

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BatchProcessor:
    """批量处理器 - 高效处理大数据集"""
    
    def __init__(self, batch_size: int = 10):
        self.system = AgenticRetrievalSystem()
        self.batch_size = batch_size
        
    def load_jsonl_generator(self, file_path: str) -> Generator[Dict, None, None]:
        """使用生成器逐行加载JSONL文件，避免内存溢出"""
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield json.loads(line.strip())
                    except json.JSONDecodeError as e:
                        logger.error(f"解析第 {line_num} 行时出错: {e}")
                        continue
    
    def count_lines(self, file_path: str) -> int:
        """统计文件行数"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return sum(1 for line in f if line.strip())
    
    def process_document_ranking_batch(self, eval_file: str, output_file: str):
        """批量处理文档级排序"""
        logger.info(f"开始批量处理文档级排序: {eval_file}")
        
        total_lines = self.count_lines(eval_file)
        logger.info(f"总计 {total_lines} 个样本")
        
        results = {}
        processed = 0
        
        batch = []
        for item in self.load_jsonl_generator(eval_file):
            batch.append(item)
            
            if len(batch) >= self.batch_size:
                # 处理当前批次
                batch_results = self.system.process_document_ranking(batch)
                results.update(batch_results)
                
                processed += len(batch)
                logger.info(f"已处理 {processed}/{total_lines} 个文档级排序样本")
                
                # 清空批次
                batch = []
                
                # 保存中间结果
                self.save_intermediate_results(results, f"{output_file}.tmp")
        
        # 处理剩余的样本
        if batch:
            batch_results = self.system.process_document_ranking(batch)
            results.update(batch_results)
            processed += len(batch)
            logger.info(f"已处理 {processed}/{total_lines} 个文档级排序样本")
        
        # 保存最终结果
        self.save_results(results, output_file)
        
        # 删除临时文件
        tmp_file = f"{output_file}.tmp"
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
        
        return results
    
    def process_chunk_ranking_batch(self, eval_file: str, output_file: str, max_samples: int = None):
        """批量处理片段级排序"""
        logger.info(f"开始批量处理片段级排序: {eval_file}")
        
        # 如果指定了最大样本数，用于测试
        if max_samples:
            print(f"限制处理样本数量: {max_samples}")
        
        results = {}
        processed = 0
        
        batch = []
        for item in self.load_jsonl_generator(eval_file):
            batch.append(item)
            
            if len(batch) >= self.batch_size:
                # 处理当前批次
                batch_results = self.system.process_chunk_ranking(batch)
                results.update(batch_results)
                
                processed += len(batch)
                print(f"已处理 {processed} 个片段级排序样本")
                
                batch = []
                
                if processed % (self.batch_size * 10) == 0:
                    self.save_intermediate_results(results, f"{output_file}.tmp")
                
                # 如果达到最大样本数，停止处理
                if max_samples and processed >= max_samples:
                    break
        
        if batch and (not max_samples or processed < max_samples):
            if max_samples:
                batch = batch[:max_samples - processed]
            batch_results = self.system.process_chunk_ranking(batch)
            results.update(batch_results)
            processed += len(batch)
            print(f"已处理 {processed} 个片段级排序样本")
        
        self.save_results(results, output_file)
        
        tmp_file = f"{output_file}.tmp"
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
        
        return results
    
    def save_results(self, results: Dict, output_file: str):
        """保存结果到JSON文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"结果已保存到: {output_file}")
    
    def save_intermediate_results(self, results: Dict, output_file: str):
        """保存中间结果"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    
    def load_results(self, file_path: str) -> Dict:
        """加载结果文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def generate_final_submission(self, doc_results_file: str, chunk_results_file: str, output_path: str):
        """从结果文件生成最终提交文件"""
        print("生成最终提交文件...")
        
        # 加载结果
        doc_results = self.load_results(doc_results_file)
        chunk_results = self.load_results(chunk_results_file)
        
        # 生成提交文件
        self.system.generate_submission_file(doc_results, chunk_results, output_path)

def main():
    BatchProcessor().generate_final_submission("/data/clj/Project/ProgrammingStudy/agentic-rag/results/test_document_results.json"
    ,"/data/clj/Project/ProgrammingStudy/agentic-rag/results/test_chunk_results.json","/data/clj/Project/ProgrammingStudy/agentic-rag/results/final_submission.csv")

if __name__ == "__main__":
    main()
