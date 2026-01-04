#%%
"""
Vector store-backed retriever
这是最基本的检索实现方式，用向量库的实现方法，例如相似性搜索和MMR搜索向量库中的文本。使用时仅需要加载embedding模型。
支持按topK、相似度得分门限以及MMR等多种方式检索相关文档。
pip install langchain_community
pip install pypdf
pip install chromadb
pip install dashscope
"""
# ----------------- 导入必要的package ----------------- #
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

import sys
import os
sys.path.append("./materials")
print(os.getcwd())
from config import rag_test_Config
config=rag_test_Config()
from langchain.embeddings import HuggingFaceEmbeddings
# # ----------------- 1.加载本地部署的向量模型 ---------------------------- #
# embed_path = "../../models/bge-large-zh-v1.5"
# # ----------------- 加载embedding模型 ----------------- #
# embeddings = HuggingFaceEmbeddings(
#     model_name=embed_path,
#     model_kwargs={"device": "cuda"},
#     encode_kwargs={"normalize_embeddings": True},
# )
#%%
#--------------------2.加载云端的向量模型----------------------------------
from langchain_community.embeddings import DashScopeEmbeddings
embeddings = DashScopeEmbeddings(model="text-embedding-v2",dashscope_api_key=config.api_key)
print(embeddings)
#%%
# ----------------- 加载文件 --------------------------- #
# pdf加载器
loader = PyPDFLoader("/root/wangshihang/rag_lecture_materials/materials/西游记影评.pdf")
# 加载分割文档
documents = loader.load_and_split()
print("documents:",documents)
#指定chunk大小
text_splitter = RecursiveCharacterTextSplitter(separators=["。"], chunk_size=128, chunk_overlap=10)
texts_chunks = text_splitter.split_documents(documents)
print("texts_chunks:",texts_chunks)
#%%
# ----------------- 存入向量库，创建retriever,将当前目录下创建db为持久化向量数据库的文件,如果已经存在则自动加载 ------------ #
vectorstore = Chroma.from_documents(texts_chunks, embeddings,collection_name="novel", persist_directory="db")
# 然后你就可以像平常一样使用vectorstore了
query="西游记"
retriever2 = vectorstore.as_retriever(
    search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.1}
)
docs = retriever2.get_relevant_documents(query)
print("docs:",docs)
#%%
query = "西游记"
# ----------------- (1) 指定topK检索 -------------------------- #
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
docs = retriever.get_relevant_documents(query)
print("TOPK检索结果:",[k.page_content for k in docs])
#%%
# ----------------- (1) 指定topK检索另一种方式 -------------------------- #
result = vectorstore.similarity_search("你好", 4)
for hits in result:
    for hit in hits:
        print(hit)
#%%
# -----------------(2) 根据相似度门限值检索 ----------------- #
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.1} #l2 distance is default
)
docs = retriever.get_relevant_documents(query)
print("相似度阈值检索结果:",[k.page_content for k in docs])
#%%
# 根据相似度门限值检索另一种检索方式
result = vectorstore.similarity_search_with_relevance_scores("西游记", k=2,score_threshold=0.1)
for hits in result:
    for hit in hits:
        print(hit)
#%%
# ----------------- (3) MMR检索:在一堆候选内容里，优先选那些既跟用户查询相关、又跟已经选过的内容不重复的条目。-------------------------- #
retriever = vectorstore.as_retriever(search_type="mmr")
docs = retriever.get_relevant_documents(query)
print("MRR检索结果:",[k.page_content for k in docs])
#%%
#-------------------(4) 父子文档检索器:创建文档时包含切割后的子文档,同时保留子文档和父亲文档的关系,先匹配子文档,然后通过父子关系链接到父文档,以此获取更广阔的上下文空间-----
import uuid
from langchain.retrievers import MultiVectorRetriever
from langchain.schema.document import Document
from langchain.storage import InMemoryStore
#%%
question_list=[]
answer_list=[]
with open("./金融QA数据集1.csv",encoding='utf-8') as f:
    lines=f.readlines()
    print(lines)
    for i,l in enumerate(lines):
        if i==0:
            continue
        temp_question=l.split(",")[0]
        temp_answer=l.split(",")[1]
        question_list.append(temp_question)
        answer_list.append(temp_answer)
#%%
print("question_list:",len(question_list))
print("answer_list:",len(answer_list))
#%%
from enum import Enum
class SearchType(str, Enum):
    """Enumerator of the types of search to perform."""

    similarity = "similarity"
    """Similarity search."""
    similarity_score_threshold = "similarity_score_threshold"
    """Similarity search with a score threshold."""
    mmr = "mmr"
    """Maximal Marginal Relevance reranking of similarity search."""

def initial_vector_db(embedding_model=embeddings,question_list=question_list,answer_list=answer_list):

    # 创建小文本分割器,用于切割每个qa中的大文本块中的小文本
    small_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    #将query文档进行通过Document类包装变成向量数据库的数据类型
    qa_list_document_list = [Document(page_content=q+"答案："+a) for q,a in zip(question_list,answer_list)]
    doc_ids = [str(uuid.uuid4()) for _ in qa_list_document_list] #为每一个文档创建唯一id
    sub_docs = []
    id_key = "doc_id"
    for i, doc in enumerate(qa_list_document_list):
        _id = doc_ids[i]  # 此时是父类的id---parent_id
        doc.metadata['type']="query_type" #将文档类型存储至元数据中
        _sub_doc = small_splitter.split_documents([doc]) #将父类文档拆分成若干个子类文档
        for _doc in _sub_doc:
            _doc.metadata[id_key]=_id #子文档的元数据存储父类文档的id
            sub_docs.append(_doc)
    store = InMemoryStore()
    # if os.path.exists("/home/wangshihang/projects/chat_API/chroma/qa_known_index"): 直接加载向量库,注意后面调通后需要修改
    # vectorstore2 = Chroma(persist_directory="/home/wangshihang/projects/chat_API/chroma/qa_index",
    #                       collection_name="qa_embedding",
    #                       embedding_function=embedding_model)
    # vectorstore_test = Chroma(persist_directory="/home/wangshihang/projects/chat_API/chroma/qa_known_online1", #qa_known_online
    #                       collection_name="qa_embedding",
    #                       embedding_function=embedding_model)
    #直接加载否则就是不断追加数据，加载数据
    vectorstore_test = Chroma(collection_name="qa_embedding",
                              collection_metadata={"hnsw:space": "cosine"},
                              embedding_function=embedding_model,
                             )  # embeddings  persist_directory="/home/wangshihang/projects/chat_API/chroma/qa_known_online1"
    qa_known_retriever = MultiVectorRetriever(vectorstore=vectorstore_test, docstore=store,
                                                   id_key=id_key,
                                                   search_kwargs={"k": 12,"score_threshold":0.5},
        search_type=SearchType.similarity_score_threshold)  # 确保使用相似度搜索) #先多拿一些子类片段,这样父类才能多链接一些出来，后面可以筛选
    qa_known_retriever.vectorstore.add_documents(sub_docs)
    qa_known_retriever.docstore.mset(list(zip(doc_ids, qa_list_document_list)))
    print("加载qa_known_retriever成功")
    return qa_known_retriever
qa_known_retriever=initial_vector_db() #实例化检索器
#%%
result=qa_known_retriever.get_relevant_documents(query="什么是信用评级")
# result=qa_known_retriever.get_relevant_documents(query="专业评级机构（如穆迪、标普、惠誉）给出什么？")
print("result:",result)
#获取QA结果
#%%
#将qa结果取出返回
print([(k.page_content.split("答案：")[0],k.page_content.split("答案：")[1]) for k in result])
#%%


