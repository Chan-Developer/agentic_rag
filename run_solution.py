import os
from batch_processor import BatchProcessor
from agentic_retrieval_solution import load_jsonl
import pandas as pd


def main():
    """主入口函数"""
    
    # 数据路径配置
    data_dir = "/data/clj/data/kaggle"
    results_dir = "/data/clj/Project/ProgrammingStudy/agentic-rag/results"
    
    
    # 创建结果目录
    os.makedirs(results_dir, exist_ok=True)
    
    print("\n请选择运行模式:")
    print("1. 测试模式 (快速测试，处理少量样本)")
    print("2. 完整模式 (处理所有数据，可能需要很长时间)")
    
    choice = input("请输入选择 (1/2): ").strip()
    
    if choice == "1":
        run_test_mode(data_dir, results_dir)
    elif choice == "2":
        run_full_mode(data_dir, results_dir)

def run_test_mode(data_dir: str, results_dir: str):
    """运行测试模式"""
    
    processor = BatchProcessor(batch_size=1)
    
    try:
        # 处理少量文档级排序样本
        doc_eval_path = f"{data_dir}/document_ranking_kaggle_eval.jsonl"
        doc_results_path = f"{results_dir}/test_document_results.json"
        
        # 处理前50个样本
        doc_data = load_jsonl(doc_eval_path)[:1]
        doc_results = processor.system.process_document_ranking(doc_data)
        processor.save_results(doc_results, doc_results_path)
        
        # 处理少量片段级排序样本
        chunk_eval_path = f"{data_dir}/chunk_ranking_kaggle_eval.jsonl"
        chunk_results_path = f"{results_dir}/test_chunk_results.json"
        
        chunk_results = processor.process_chunk_ranking_batch(
            chunk_eval_path, 
            chunk_results_path, 
            max_samples=100
        )
        
        # 生成测试提交文件
        test_submission_path = f"{data_dir}/test_submission.csv"
        processor.generate_final_submission(
            doc_results_path, 
            chunk_results_path, 
            test_submission_path
        )
        
        print(f" 文档级排序: {len(doc_results)} 个样本")
        print(f" 片段级排序: {len(chunk_results)} 个样本")
        print(f" 测试提交文件: {test_submission_path}")
        
        
    except Exception as e:
        print(f" 测试模式执行失败: {str(e)}")

def run_full_mode(data_dir: str, results_dir: str):
    
    processor = BatchProcessor(batch_size=1)
    
    try:
        doc_eval_path = f"{data_dir}/document_ranking_kaggle_dev.jsonl"
        doc_results_path = f"{results_dir}/document_ranking_results.json"
        doc_results = processor.process_document_ranking_batch(doc_eval_path, doc_results_path)
        
        # 处理片段级排序
        chunk_eval_path = f"{data_dir}/chunk_ranking_kaggle_dev.jsonl"
        chunk_results_path = f"{results_dir}/chunk_ranking_results.json"
        
        chunk_results = processor.process_chunk_ranking_batch(
            chunk_eval_path, 
            chunk_results_path
        )
        
        # 生成最终提交文件
        final_submission_path = f"{data_dir}/final_submission.csv"
        processor.generate_final_submission(
            doc_results_path, 
            chunk_results_path, 
            final_submission_path
        )
        
        print(f" 文档级排序: {len(doc_results)} 个样本")
        print(f" 片段级排序: {len(chunk_results)} 个样本")
        print(f" 最终提交文件: {final_submission_path}")
        
    except Exception as e:
        print(f" 完整模式执行失败: {str(e)}")

if __name__ == "__main__":
    main()
