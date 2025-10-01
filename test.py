
# 1.自定义文档分块
#ServiceContext.from_defaults()：定义全局处理组件的配置（如分块、嵌入模型、LLM）
# NodeParser：负责将 Document 切片为 Node（分块逻辑）
from llama_index.core import ServiceContext
from llama_index.core.node_parser import SentenceSplitter
# 定义分块规则（自定义文档切片）
node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=64)
# 配置全局服务（包含分块、模型等）
service_context = ServiceContext.from_defaults(
    node_parser=node_parser,  # 指定分块方式
    llm=my_llm,               # 指定 LLM
    embed_model=my_embed_model # 指定嵌入模型
)

# 2.自定义向量存储
import chromadb
from llama_index.core import StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore

# 初始化 Chroma 客户端
chroma_client = chromadb.PersistentClient(path="./chroma_db")  # 持久化存储
collection = chroma_client.create_collection("my_data")

# 创建 Chroma 向量存储
vector_store = ChromaVectorStore(chroma_collection=collection)

# 构建 StorageContext
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 3.自定义检索
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever

# 基于向量存储创建索引
index = VectorStoreIndex(nodes, storage_context=storage_context)

# 自定义 Retriever
custom_retriever = VectorIndexRetriever(
    index=index,
    similarity_top_k=5,        # 返回 Top 5 结果
    vector_store_query_mode="hybrid",  # 混合检索（向量 + 关键词）
    alpha=0.6,                  # 向量相似度权重（0=纯关键词，1=纯向量）
    # 过滤条件（如按元数据）
    filters=MetadataFilters(filters=[
        ExactMatchFilter(key="category", value="research")
    ])
)

# 使用自定义 Retriever
query_engine = index.as_query_engine(retriever=custom_retriever)


