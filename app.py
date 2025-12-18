import streamlit as st
import os
import pandas as pd
import requests
from bs4 import BeautifulSoup
import shutil
import torch
from typing import List

# --- 라이브러리 로드 ---
try:
    from dotenv import load_dotenv
    load_dotenv()
    
    from huggingface_hub import login
    from langchain_core.documents import Document
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    from langchain_huggingface import HuggingFacePipeline
    from langchain.chains import RetrievalQA 
    from langchain_core.prompts import PromptTemplate
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    # ⚠️ [추가] 하이브리드 검색(키워드+의미)을 위한 라이브러리
    from langchain_community.retrievers import BM25Retriever
    from langchain.retrievers import EnsembleRetriever

except ImportError as e:
    st.error(f"라이브러리 오류: {e}")
    st.warning("터미널에 다음을 입력하세요: ./venv/bin/pip install rank_bm25")
    st.stop()

# -------------------- 1. 설정 --------------------

st.set_page_config(page_title="창조과학 심층 분석 챗봇", page_icon="🔬", layout="wide")
st.title("🔬 창조과학 심층 분석 챗봇 (Hybrid Search)")
st.caption("✨ 키워드 검색(BM25)과 의미 검색(Vector)을 결합하여 정확한 문서를 찾아냅니다.")

# 🔐 토큰 로그인
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if hf_token:
    try:
        login(token=hf_token)
    except: pass

# --- 모델 설정 ---
MODEL_ID = "google/gemma-2b-it"
EMBEDDING_MODEL_ID = "jhgan/ko-sroberta-multitask"

PERSIST_DIRECTORY = "./chroma_db_gemma" 
SOURCE_CSV_PATH = 'Creation.csv'
CRAWLED_CSV_PATH = 'creation_science_data.csv'

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------- 2. 데이터 처리 --------------------

def crawl_creation_article(url, title):
    """본문 내용을 가져오되, 하단의 노이즈를 제거합니다."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        response.encoding = 'utf-8'
        soup = BeautifulSoup(response.text, 'html.parser')
        
        content_area = soup.find(class_='board_txt_area') or soup.find(class_='fr-view') or soup.find('body')
        
        if not content_area: return {'content': '', 'url': url}
        
        text_content = []
        
        # p, div, li 태그를 순서대로 훑으며 본문 추출
        for element in content_area.find_all(['p', 'div', 'li']):
            text = element.get_text(strip=True)
            
            if len(text) < 2: continue

            # 하단 링크 영역 차단 (키워드 기반 중단)
            stop_keywords = ["참조 :", "참조:", "출처 :", "출처:", "번역 :", "번역:", "Related Articles", "관련기사"]
            if any(keyword in text for keyword in stop_keywords):
                break 
            
            if text.startswith("http") or text.startswith("www"):
                continue

            text_content.append(text)
            
        if len(text_content) < 3: 
            return {'content': '', 'url': url}

        return {'content': '\n'.join(text_content), 'url': url}
    except:
        return {'content': '', 'url': url}

def prepare_documents():
    if not os.path.exists(SOURCE_CSV_PATH):
        st.error(f"'{SOURCE_CSV_PATH}' 파일이 없습니다."); st.stop()
        
    if os.path.exists(CRAWLED_CSV_PATH):
        df = pd.read_csv(CRAWLED_CSV_PATH)
    else:
        df_source = pd.read_csv(SOURCE_CSV_PATH)
        crawled_list = []
        progress = st.progress(0, text="데이터 수집 중...")
        for i, row in df_source.iterrows():
            url = row.get('URL') or row.get('url')
            title = row.get('Title') or row.get('title')
            if url:
                data = crawl_creation_article(url, title)
                crawled_list.append({'title': title, 'url': url, 'content': data['content']})
            progress.progress((i + 1) / len(df_source))
        progress.empty()
        df = pd.DataFrame(crawled_list)
        df.to_csv(CRAWLED_CSV_PATH, index=False)

    raw_documents = []
    for _, row in df.iterrows():
        content = str(row.get('content', ''))
        if len(content) < 50: continue 
        doc = Document(
            page_content=f"제목: {row.get('title')}\n내용: {content}",
            metadata={'source': row.get('url'), 'title': row.get('title')}
        )
        raw_documents.append(doc)

    if not raw_documents: st.error("문서 없음"); st.stop()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       
        chunk_overlap=100      
    )
    return text_splitter.split_documents(raw_documents)

# -------------------- 3. RAG 시스템 (하이브리드 검색 적용) --------------------

@st.cache_resource
def setup_rag():
    documents = prepare_documents()
    
    # 1. 의미 검색기 (Vector Search) - Chroma
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_ID)
    
    if os.path.exists(PERSIST_DIRECTORY):
        try:
            vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
        except:
            shutil.rmtree(PERSIST_DIRECTORY, ignore_errors=True)
            vectorstore = Chroma.from_documents(documents, embeddings, persist_directory=PERSIST_DIRECTORY)
    else:
        vectorstore = Chroma.from_documents(documents, embeddings, persist_directory=PERSIST_DIRECTORY)
    
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 2. ⚠️ [추가] 키워드 검색기 (Keyword Search) - BM25
    # 특정 단어(예: 폭탄먼지벌레)가 정확히 들어간 문서를 찾는데 탁월함
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 3

    # 3. ⚠️ [추가] 앙상블 검색기 (Ensemble Retriever)
    # 키워드 검색(0.5) + 의미 검색(0.5) 가중치를 섞어서 최적의 문서 추출
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
    )

    st.info("🔥 Gemma-2B 모델 로딩 중...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=1024,
        temperature=0.1,
        repetition_penalty=1.1,
        return_full_text=False,
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    prompt = PromptTemplate.from_template("""<start_of_turn>user
당신은 창조과학 전문 연구원입니다.
아래 [참고 문맥]을 바탕으로 질문에 대해 보고서 형식으로 상세히 답변하세요.

**답변 작성 규칙:**
1. 문맥에 있는 내용만 사용하여 답변하세요.
2. 서론, 본론(번호 매기기), 결론 형식으로 작성하세요.
3. 관련 없는 문서는 무시하세요.

[참고 문맥]:
{context}

질문: {question}<end_of_turn>
<start_of_turn>model
""")
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=ensemble_retriever, # ⚠️ 앙상블 검색기 연결
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain

try:
    qa_chain = setup_rag()
except Exception as e:
    st.error(f"초기화 오류: {e}")
    st.stop()

# -------------------- 4. UI --------------------

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if user_input := st.chat_input("질문을 입력하세요..."):
    st.chat_message("user").write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("🔍 키워드와 의미를 함께 분석하여 검색 중...")
        
        try:
            res = qa_chain.invoke({"query": user_input})
            answer = res['result']
            sources = list(set([d.metadata['source'] for d in res['source_documents']]))
            
            source_md = "\n\n---\n**📚 참조 문서:**\n" + "\n".join([f"- {s}" for s in sources])
            
            final_msg = answer + source_md
            placeholder.markdown(final_msg)
            st.session_state.messages.append({"role": "assistant", "content": final_msg})
        except Exception as e:
            placeholder.error(f"오류: {e}")